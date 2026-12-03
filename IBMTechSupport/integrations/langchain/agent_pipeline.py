"""기존 V1 Controller, 검색 도구, 문서 읽기 및 검증기를 LangChain Agent로 통합한다.

create_agent가 모델과 도구의 반복 호출을 담당하며, 요청별 상태 객체가
기존 Harness의 실행 예산과 시간 제한을 유지한다. 최종 후보는 별도의
검증기를 통과해야 반환된다. 검증 실패 또는 잘못된 행동은 같은 요청의
상태에 기록하고 남은 실행 예산 안에서 Agent를 다시 실행한다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import deque

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError

from .agent_model import ROOT, ControllerActionError, QwenControllerChatModel, load_native_controller
from .agent_state import AgentRequestState, ExecutionLimitError
from .agent_verifier import create_verifier


def run_agent(question, backend, limits=None, *, on_progress=None):
    """공유 모델 프로세스를 이용해 독립적인 질문 하나를 실행한다."""
    state = AgentRequestState(question, backend, limits, on_progress=on_progress)
    native = state.native
    model = QwenControllerChatModel(
        plan_fn=state.plan,
        request_fn=state.request,
        cache=False,
    )
    agent = create_agent(model=model, tools=state.create_tools())
    verifier = create_verifier(state)

    def finish(result):
        """승인된 결과와 요청 단위 통계만 반환한다."""
        return {
            "question": state.question,
            **result,
            "stats": dict(state.stats),
            "seconds": state.clock() - state.started,
        }

    def stopped(reason):
        """실행 실패 시 미검증 답변 및 출처를 노출하지 않는다."""
        return finish({
            "answer": native.ABSTAIN,
            "reason": reason,
            "sources": [],
            "verification": None,
            "normal_termination": False,
        })

    try:
        while True:
            state.remaining_seconds()
            if state.stats["controller_calls"] >= state.limits.max_steps:
                return stopped("step_limit")

            # Controller는 메시지 대신 요청 상태의 실제 도구 관측값을 사용한다.
            # 재시작할 때도 동일한 상태와 예산을 유지하므로 제한이 초기화되지 않는다.
            try:
                output = agent.invoke(
                    {"messages": [HumanMessage(content=state.question)]},
                    config={"recursion_limit": 4 * state.limits.max_steps + 16},
                )
            except ControllerActionError as error:
                state.record_invalid(str(error))
                continue

            messages = output.get("messages", [])
            if not messages or not isinstance(messages[-1], AIMessage):
                state.record_invalid("Agent did not return a final AIMessage")
                continue

            # LangChain의 종료는 후보 생성 종료일 뿐, 답변 승인을 의미하지 않는다.
            result = verifier.invoke(messages[-1])
            verification = result.get("verification")
            if verification is not None:
                state.emit("verification_completed", step=state.stats["controller_calls"],
                           passed=verification["passed"])
            if result["reason"] in {"answered", "model_refused"}:
                return finish(result)
            if result["reason"] not in {"answer_not_verified", "invalid_evidence"}:
                return stopped("verification_error")
            # 검증기는 실패 사유를 state.history에 추가한다.
            # 다음 호출에서 Qwen이 재검색, 추가 읽기, 수정 답변 또는 거부를 선택한다.
    except ExecutionLimitError as error:
        return stopped(error.reason)
    except TimeoutError:
        state.stats["timeouts"] += 1
        return stopped("timeout")
    except native.BackendError:
        state.stats["backend_errors"] += 1
        return stopped("backend_error")
    except GraphRecursionError:
        return stopped("graph_recursion_limit")
    except (ValueError, TypeError, KeyError):
        # 잘못된 검증 결과 등 내부 오류는 답변 승인으로 처리하지 않는다.
        state.stats["internal_errors"] += 1
        return stopped("internal_error")


def self_test():
    """가짜 백엔드로 실제 LangChain 실행 루프와 종료 정책을 확인한다."""
    native = load_native_controller()
    question = "Does StoredIQ support TLS 1.2?"
    answer = "StoredIQ supports TLS 1.2."
    search = {"type": "tool_call", "name": "search", "arguments": {
        "query": question, "strategy": "hybrid", "top_k": 1,
    }}
    read = {"type": "tool_call", "name": "read_document", "arguments": {
        "chunk_id": "c1", "offset": 0, "max_chars": 6000,
    }}
    final = {"type": "final", "answer": answer, "evidence_ids": ["e1"]}
    refuse = {"type": "final", "answer": native.ABSTAIN, "evidence_ids": []}
    invalid = {"type": "final", "answer": answer, "evidence_ids": ["missing"]}
    accepted = {"passed": True, "grounding": 0.9,
                "applicability": {"YES": 0.9, "NO": 0.05, "UNCERTAIN": 0.05}}
    rejected = {"passed": False, "grounding": 0.0,
                "applicability": {"YES": 0.9, "NO": 0.05, "UNCERTAIN": 0.05}}

    class FixtureBackend:
        """정해진 행동을 반환하고 실제 호출 입력을 기록한다."""

        def __init__(self, actions, scores=(), failure=None):
            self.actions = deque(actions)
            self.scores = deque(scores)
            self.calls = []
            self.requests = []
            self.failure = failure

        def call(self, operation, data, timeout):
            assert 0 < timeout <= 90
            self.calls.append(operation)
            if operation == self.failure:
                raise TimeoutError("fixture timeout")
            if operation == "plan":
                self.requests.append(data)
                return {"raw": json.dumps(self.actions.popleft()), "finish_reason": "eos",
                        "input_tokens": 10, "output_tokens": 5}
            if operation == "search":
                return [{"chunk_id": "c1", "filename": "test.txt", "text": answer}]
            if operation == "verify":
                assert data["documents"][0]["chunk_id"] == "c1"
                assert data["question"] == question
                return self.scores.popleft()
            raise AssertionError(f"Unexpected operation: {operation}")

    backend = FixtureBackend([search, read, final], [accepted])
    progress = []
    result = run_agent(question, backend, on_progress=progress.append)
    assert result["reason"] == "answered" and result["answer"] == answer
    assert [event["event"] for event in progress] == [
        "planning", "search_started", "search_completed", "planning",
        "document_read_started", "document_read_completed", "planning",
        "verification_started", "verification_completed",
    ]
    assert progress[-1]["passed"] is True
    assert all(set(event) <= {"event", "step", "count", "evidence_id", "passed"}
               for event in progress)
    assert result["sources"][0]["evidence_id"] == "e1"
    assert backend.calls == ["plan", "search", "plan", "plan", "verify"]
    assert result["stats"]["tool_executions"] == 2
    assert result["stats"]["controller_calls"] == 3
    assert backend.requests[2]["state"]["available_evidence_ids"] == ["e1"]

    backend = FixtureBackend([search, read, final, final], [rejected, accepted])
    result = run_agent(question, backend)
    assert result["reason"] == "answered"
    assert result["stats"]["verification_rejections"] == 1
    assert backend.requests[-1]["history"][-1]["error"] == "answer_not_verified"
    assert result["stats"]["controller_calls"] == 4

    backend = FixtureBackend([invalid, search, read, final], [accepted])
    result = run_agent(question, backend)
    assert result["reason"] == "answered" and result["stats"]["invalid_actions"] == 1
    assert backend.requests[1]["history"][-1]["error"] == "invalid_action"

    backend = FixtureBackend([refuse])
    result = run_agent(question, backend)
    assert result["reason"] == "model_refused" and result["normal_termination"]
    assert not result["sources"] and backend.calls == ["plan"]

    backend = FixtureBackend([invalid] * 3)
    result = run_agent(question, backend)
    assert result["reason"] == "invalid_action_limit" and not result["sources"]

    backend = FixtureBackend([search, search, refuse])
    result = run_agent(question, backend)
    assert result["reason"] == "model_refused"
    assert result["stats"]["repeated_calls"] == 1 and backend.calls.count("search") == 1

    backend = FixtureBackend([search, read, final], [rejected])
    result = run_agent(question, backend, native.Limits(max_steps=3))
    assert result["reason"] == "step_limit" and result["answer"] == native.ABSTAIN
    assert not result["sources"] and not result["normal_termination"]

    for operation in ("plan", "search", "verify"):
        backend = FixtureBackend([search, read, final], [accepted], failure=operation)
        result = run_agent(question, backend)
        assert result["reason"] == "timeout", (operation, result)
        assert result["answer"] == native.ABSTAIN and not result["sources"]

    backend = FixtureBackend([search, read, final], [{**accepted, "grounding": float("nan")}])
    result = run_agent(question, backend)
    assert result["reason"] == "internal_error" and not result["sources"]
    print("LangChain Agent Pipeline Self Test: OK")


def main():
    """자체 테스트 또는 실제 Qwen Agent 추론을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    native = load_native_controller()
    question = native.text_arg(args.question, "question", 6000)
    limits = native.Limits()
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        result = run_agent(question, worker, limits)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        worker.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
