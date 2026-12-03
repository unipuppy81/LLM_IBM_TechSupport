"""LangGraph Agent의 Qwen Controller 노드를 구현한다.

기존 V1의 제한된 행동 선택 모델을 재사용하고, 검증된 행동에 따라
검색, 문서 읽기, 답변 검증, 거부 또는 종료 경로를 결정한다.
이 노드는 도구를 직접 실행하거나 후보 답변을 최종 승인하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from copy import deepcopy

from .graph_state import (
    ABSTAIN, ROOT, AgentState, backend_timeout, controller_request,
    create_initial_state, load_native_controller,
    remaining_seconds, stop_update,
)


def controller_node(state: AgentState, backend, *, native=None,
                    clock=time.monotonic, on_progress=None) -> dict:
    """현재 상태에 대한 행동을 판단하고 다음 노드용 상태 변경값을 반환한다."""
    native = native if native is not None else load_native_controller()
    stats = dict(state["stats"])

    def bump(name):
        stats[name] = stats.get(name, 0) + 1

    def stop(reason):
        return {**stop_update(reason), "stats": stats}

    def invalid(detail, *, invalid_arguments=False, history_item=None):
        bump("invalid_actions")
        if invalid_arguments:
            bump("invalid_arguments")
        streak = state["invalid_streak"] + 1
        history = deepcopy(state["history"])
        history.append(history_item if history_item is not None else {
            "error": "invalid_action", "detail": str(detail),
            "allowed_actions": current["allowed_actions"],
            "valid_formats": native.action_examples(current),
        })
        update = {"stats": stats, "history": history,
                  "invalid_streak": streak, "action": None, "route": "controller"}
        if streak >= state["limits"]["max_invalid"]:
            update.update(stop("invalid_action_limit"))
        return update

    if state["route"] != "controller":
        raise ValueError("Controller requires route=controller")
    try:
        remaining_seconds(state, clock=clock)
        if stats.get("controller_calls", 0) >= state["limits"]["max_steps"]:
            return stop("step_limit")
        request = controller_request(state, native, clock=clock)
        current = request["state"]
        if on_progress is not None:
            try:
                on_progress({"event": "planning", "step": stats.get("controller_calls", 0) + 1})
            except Exception:
                pass
        response = backend.call("plan", request, backend_timeout(state, clock=clock))
        bump("controller_calls")
        remaining_seconds(state, clock=clock)
    except TimeoutError:
        bump("timeouts")
        return stop("timeout")
    except native.BackendError:
        bump("backend_errors")
        return stop("backend_error")

    try:
        if not isinstance(response, dict):
            raise ValueError("Controller response must be an object")
        if response.get("finish_reason") == "length":
            raise ValueError("Action generation hit the token limit")
        if response.get("generation_error"):
            raise native.ActionError(response["generation_error"], "invalid_arguments")
        if response.get("finish_reason") != "eos":
            raise ValueError("Controller did not finish normally")
        action = native.parse_action(response["raw"])
        if action["type"] == "tool_call":
            name = action["name"]
            if name not in current["allowed_actions"]:
                if current["remaining_tool_calls"] == 0:
                    bump("tool_requests")
                    return stop("tool_limit")
                raise native.ActionError("Tool unavailable in current state; search before read_document",
                                         "invalid_arguments")
            # 도구 요청 예산과 중복 호출은 실제 도구 노드에서 처리한다.
            return {"action": action, "route": name, "stats": stats}

        answer, ids = action["answer"], action["evidence_ids"]
        if answer == ABSTAIN:
            if ids:
                raise native.ActionError("Refusal must have empty evidence_ids")
            return {"action": action, "route": "refuse", "stats": stats}
        if ABSTAIN in answer or not ids or any(i not in state["evidence"] for i in ids):
            return invalid("Answer must cite actually read evidence", history_item={
                "error": "invalid_evidence",
                "detail": "Search chunk_ids are NOT evidence_ids. You must call read_document before answering. Use only evidence_ids returned by read_document.",
                "invalid_ids": [i for i in ids if i not in state["evidence"]],
                "available_chunk_ids": list(state["found"]),
                "available_evidence_ids": list(state["evidence"]),
                "allowed_actions": current["allowed_actions"],
                "valid_formats": native.action_examples(current),
            })
        return {"action": action, "route": "verify", "stats": stats}
    except (ValueError, TypeError, KeyError) as error:
        return invalid(error, invalid_arguments=(isinstance(error, native.ActionError)
                                                 and error.kind == "invalid_arguments"))


def create_controller_node(backend, *, native=None, clock=time.monotonic, on_progress=None):
    """StateGraph에 등록할 단일 State 인자 노드를 생성한다."""
    def node(state: AgentState) -> dict:
        return controller_node(state, backend, native=native, clock=clock,
                               on_progress=on_progress)
    return node


def self_test(native=None):
    """가짜 모델 응답으로 행동 분기, 오류 복구, 종료 조건을 검사한다."""
    from unittest.mock import Mock

    native = native if native is not None else load_native_controller()
    limits = native.Limits(max_steps=3, max_invalid=2, max_tool_calls=2)
    backend = Mock()
    search = {"type": "tool_call", "name": "search", "arguments": {
        "query": "TLS", "strategy": "hybrid", "top_k": 1}}
    read = {"type": "tool_call", "name": "read_document", "arguments": {
        "chunk_id": "c1", "offset": 0, "max_chars": 1000}}
    final = {"type": "final", "answer": "TLS 1.2", "evidence_ids": ["e1"]}
    refuse = {"type": "final", "answer": ABSTAIN, "evidence_ids": []}
    node = create_controller_node(backend, native=native)

    def run(state, action):
        backend.call.side_effect = None
        backend.call.return_value = {"raw": json.dumps(action), "finish_reason": "eos"}
        original = deepcopy(state)
        result = node(state)
        assert state == original, "Node mutated input state"
        return result

    state = create_initial_state("TLS?", limits)
    update = run(state, search)
    assert update["route"] == "search" and update["action"] == search
    assert update["stats"] == {"controller_calls": 1}
    assert backend.call.call_args.args[0] == "plan"
    assert backend.call.call_args.args[1]["original_question"] == "TLS?"
    assert 0 < backend.call.call_args.args[2] <= limits.call_timeout
    assert run(state, read)["route"] == "controller"
    assert run(state, final)["history"][-1]["error"] == "invalid_evidence"
    state["found"]["c1"] = {"chunk_id": "c1", "filename": "a.txt", "text": "TLS 1.2"}
    assert run(state, read)["route"] == "read_document"
    state["evidence"]["e1"] = {**state["found"]["c1"], "start": 0, "end": 7}
    approved_candidate = run(state, final)
    assert approved_candidate["route"] == "verify" and "answer" not in approved_candidate
    assert run(state, refuse)["route"] == "refuse"
    print("Search / Read / Verify / Refuse Routing: PASS")

    bad = create_initial_state("TLS?", limits)
    bad.update(run(bad, read))
    assert bad["invalid_streak"] == 1
    bad.update(run(bad, read))
    assert bad["reason"] == "invalid_action_limit" and bad["route"] == "end"
    exhausted = create_initial_state("TLS?", limits)
    exhausted["stats"]["tool_requests"] = limits.max_tool_calls
    assert run(exhausted, search)["reason"] == "tool_limit"
    exhausted["stats"]["controller_calls"] = limits.max_steps
    calls = backend.call.call_count
    assert run(exhausted, search)["reason"] == "step_limit"
    assert backend.call.call_count == calls
    print("Invalid Action / Execution Budget: PASS")

    fresh = create_initial_state("TLS?", limits)
    for error, reason in ((TimeoutError("test"), "timeout"),
                          (native.BackendError("test"), "backend_error")):
        backend.call.side_effect = error
        update = node(fresh)
        assert update["route"] == "end" and update["reason"] == reason
        assert update["answer"] == ABSTAIN and not update["normal_termination"]
    print("Timeout / Backend Failure: PASS")
    print("LangGraph Qwen Controller Self Test: OK")


def main():
    """자체 테스트 또는 실제 GPU 행동 판단을 실행한다."""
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
        state = create_initial_state(args.question, limits)
        update = controller_node(state, backend, native=native)
        print(json.dumps({**update, "tool_executed": False}, ensure_ascii=False, indent=2))
        return 0 if update["route"] in {"search", "read_document", "verify", "refuse"} else 1
    finally:
        backend.close()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
