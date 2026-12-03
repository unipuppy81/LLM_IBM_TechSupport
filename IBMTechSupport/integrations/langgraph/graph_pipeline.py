"""LangGraph 기반 Tool Calling Agent의 전체 실행 그래프를 구성한다.

기존 V1의 Qwen Controller, 검색 엔진, 근거 검증기 및 실행 제한을 재사용한다.
StateGraph가 노드 사이의 상태 전달, 조건부 분기와 반복 실행을 담당한다.
모델 프로세스는 그래프 외부에서 관리하며 질문마다 독립적인 상태를 생성한다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from copy import deepcopy

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from .graph_state import (
    ABSTAIN, ROOT, AgentState, create_initial_state, load_native_controller, stop_update,
)
from .graph_controller import create_controller_node
from .graph_search import create_search_node
from .graph_read import create_read_node
from .graph_verifier import create_verify_node, validate_verification
from .graph_routing import (
    create_refuse_node, route_after_controller, route_after_tool,
    route_after_verify, validate_terminal_state,
)


def build_graph(backend, *, native=None, clock=time.monotonic, on_progress=None):
    """기존 노드와 조건부 간선을 등록하고 실행 그래프를 생성한다."""
    native = native if native is not None else load_native_controller()
    options = dict(native=native, clock=clock, on_progress=on_progress)
    graph = StateGraph(AgentState)
    graph.add_node("controller", create_controller_node(backend, **options))
    graph.add_node("search", create_search_node(backend, **options))
    graph.add_node("read_document", create_read_node(**options))
    graph.add_node("verify", create_verify_node(backend, **options))
    graph.add_node("refuse", create_refuse_node(clock=clock))

    graph.add_edge(START, "controller")
    graph.add_conditional_edges("controller", route_after_controller, {
        "controller": "controller",
        "search": "search",
        "read_document": "read_document",
        "verify": "verify",
        "refuse": "refuse",
        "end": END,
    })
    for name in ("search", "read_document"):
        graph.add_conditional_edges(name, route_after_tool, {
            "controller": "controller", "end": END,
        })
    graph.add_conditional_edges("verify", route_after_verify, {
        "controller": "controller", "end": END,
    })
    graph.add_edge("refuse", END)
    return graph.compile()


def run_agent(question, backend, limits=None, *, native=None,
              clock=time.monotonic, on_progress=None):
    """독립적인 요청 상태로 그래프를 실행하고 검증된 최종 결과만 반환한다."""
    native = native if native is not None else load_native_controller()
    limits = native.Limits() if limits is None else limits
    initial = create_initial_state(question, limits, clock=clock)
    graph = build_graph(backend, native=native, clock=clock, on_progress=on_progress)
    # 한 행동은 Controller와 후속 노드 최대 두 개를 실행한다.
    # 마지막 한도 검사 및 그래프 자체의 종료 처리에 여유를 둔다.
    config = {"recursion_limit": 2 * limits.max_steps + 8}
    try:
        state = graph.invoke(initial, config=config)
    except GraphRecursionError:
        # 비정상적인 그래프 반복에서도 후보 답변은 반환하지 않는다.
        state = {**initial, **stop_update("step_limit")}
    validate_terminal_state(state)
    if state["reason"] == "answered":
        if not validate_verification(state["verification"], native):
            raise ValueError("Final verification did not pass")
    sources = [
        {"evidence_id": eid, **deepcopy(state["evidence"][eid])}
        for eid in state["final_ids"]
    ]
    return {
        "question": state["question"],
        "answer": state["answer"],
        "reason": state["reason"],
        "sources": sources,
        "verification": deepcopy(state["verification"]),
        "normal_termination": state["normal_termination"],
        "stats": dict(state["stats"]),
        "seconds": max(0.0, clock() - initial["started"]),
    }


def self_test(native=None):
    """모의 모델로 실제 StateGraph 실행, 분기, 제한 및 상태 격리를 검사한다."""
    native = native if native is not None else load_native_controller()
    text = "StoredIQ supports TLS 1.2."
    search = {"type": "tool_call", "name": "search", "arguments": {
        "query": "StoredIQ TLS", "strategy": "hybrid", "top_k": 1}}
    read = {"type": "tool_call", "name": "read_document", "arguments": {
        "chunk_id": "c1", "offset": 0, "max_chars": 1000}}
    final = {"type": "final", "answer": text, "evidence_ids": ["e1"]}
    refusal = {"type": "final", "answer": ABSTAIN, "evidence_ids": []}
    passed = {"passed": True, "grounding": 1.0,
              "applicability": {"YES": 0.9, "NO": 0.05, "UNCERTAIN": 0.05}}
    failed = {**passed, "passed": False, "grounding": 0.0}

    class FakeBackend:
        """행동을 순서대로 반환하며 실제 노드의 입력을 기록한다."""

        def __init__(self, actions, scores=(), error=None):
            self.actions = iter(actions)
            self.scores = iter(scores)
            self.error = error
            self.calls = []

        def call(self, operation, data, timeout):
            assert 0 < timeout <= 90.0
            self.calls.append((operation, deepcopy(data)))
            if operation == "plan":
                if self.error is not None:
                    raise self.error
                return {"raw": json.dumps(next(self.actions)), "finish_reason": "eos"}
            if operation == "search":
                return [{"chunk_id": "c1", "filename": "a.txt", "text": text}]
            if operation == "verify":
                assert data["documents"][0]["text"] == text
                return deepcopy(next(self.scores))
            raise AssertionError(operation)

    events = []
    backend = FakeBackend([search, read, final], [passed])
    result = run_agent("TLS?", backend, native=native, on_progress=events.append)
    assert result["reason"] == "answered" and result["answer"] == text
    assert result["normal_termination"] and result["sources"][0]["evidence_id"] == "e1"
    assert result["stats"]["controller_calls"] == 3
    assert result["stats"]["tool_executions"] == 2
    assert [op for op, _ in backend.calls] == ["plan", "search", "plan", "plan", "verify"]
    plans = [data for op, data in backend.calls if op == "plan"]
    assert plans[1]["history"][-1]["observation"]["results"][0]["chunk_id"] == "c1"
    assert plans[2]["history"][-1]["observation"]["evidence_id"] == "e1"
    assert events[-1]["event"] == "verification_completed" and events[-1]["passed"] is True
    print("StateGraph Search / Read / Verify: PASS")

    backend = FakeBackend([search, read, final, final], [failed, passed])
    result = run_agent("TLS?", backend, native=native)
    assert result["reason"] == "answered" and result["stats"]["verification_calls"] == 2
    assert result["stats"]["verification_rejections"] == 1
    assert [data for op, data in backend.calls if op == "plan"][-1]["history"][-1]["error"] == "answer_not_verified"
    result = run_agent("TLS?", FakeBackend([search, read, final, refusal], [failed]), native=native)
    assert result["reason"] == "model_refused" and result["answer"] == ABSTAIN
    assert not result["sources"] and result["verification"] is None
    print("Verification Retry / Rejected Answer Blocking: PASS")

    backend = FakeBackend([refusal])
    result = run_agent("Unrelated question", backend, native=native)
    assert result["reason"] == "model_refused" and result["normal_termination"]
    assert not result["sources"] and not backend.calls[0][1]["history"]
    assert not backend.calls[0][1]["state"]["available_evidence_ids"]
    print("Explicit Refusal / State Isolation: PASS")

    result = run_agent("TLS?", FakeBackend([search, search]), native.Limits(max_steps=2), native=native)
    assert result["reason"] == "step_limit" and result["answer"] == ABSTAIN
    assert not result["sources"] and not result["normal_termination"]
    assert result["stats"]["repeated_calls"] == 1 and result["stats"]["tool_executions"] == 1
    # 마지막 허용 행동이 검증이라면 정상적으로 완료해야 한다.
    result = run_agent("TLS?", FakeBackend([search, read, final], [passed]), native.Limits(max_steps=3), native=native)
    assert result["reason"] == "answered"
    result = run_agent("TLS?", FakeBackend([search, search]), native.Limits(max_tool_calls=1), native=native)
    assert result["reason"] == "tool_limit" and not result["sources"]
    for error, reason in ((TimeoutError("test"), "timeout"),
                          (native.BackendError("test"), "backend_error")):
        result = run_agent("TLS?", FakeBackend([], error=error), native=native)
        assert result["reason"] == reason and not result["normal_termination"]
        assert result["answer"] == ABSTAIN and not result["sources"]
    print("Step / Tool Limit / Duplicate / Timeout / Backend Failure: PASS")
    print("LangGraph Agent Pipeline Self Test: OK")


def main():
    """자체 테스트 또는 실제 Qwen 그래프 추론을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()
    native = load_native_controller()
    if args.self_test:
        self_test(native)
        return 0
    limits = native.Limits()
    backend = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        result = run_agent(args.question, backend, limits, native=native)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["normal_termination"] else 1
    finally:
        backend.close()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
