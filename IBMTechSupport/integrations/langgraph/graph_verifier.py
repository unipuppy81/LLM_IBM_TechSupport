"""LangGraph Agent의 최종 답변 검증 노드를 구현한다.

기존 V1의 NLI Grounding 및 Applicability 판정 기준을 유지한다.
실제로 읽은 근거만 검증에 사용하고, 실패 시 Controller로 복귀한다.
검증된 답변만 최종 상태에 등록하며 원본 State는 변경하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from copy import deepcopy

from .graph_controller import controller_node
from .graph_read import read_document_node
from .graph_search import emit_progress, search_node
from .graph_state import (
    ABSTAIN, ROOT, AgentState, backend_timeout, controller_request,
    create_initial_state, load_native_controller, remaining_seconds, stop_update,
)


def validate_verification(result, native):
    """검증 점수의 범위와 기존 판정 기준의 일관성을 검사한다."""
    if not isinstance(result, dict):
        raise ValueError("Invalid verification result")
    app = result.get("applicability")
    if not isinstance(app, dict):
        raise ValueError("Invalid applicability scores")
    grounding = result.get("grounding")
    scores = [grounding, app.get("YES"), app.get("NO"), app.get("UNCERTAIN")]
    if not all(type(value) in (int, float) and 0 <= value <= 1
               and math.isfinite(value) for value in scores):
        raise ValueError("Nonfinite or out-of-range verification scores")
    passed = (grounding >= native.NLI_THRESHOLD
              and app["YES"] >= native.APP_THRESHOLD
              and app["YES"] > max(app["NO"], app["UNCERTAIN"]))
    if type(result.get("passed")) is not bool or result["passed"] != passed:
        raise ValueError("Inconsistent verification decision")
    return passed


def verify_node(state: AgentState, backend, *, native=None,
                clock=time.monotonic, on_progress=None) -> dict:
    """후보 답변을 검증하고 승인, 재판단 또는 실패 종료 상태를 반환한다."""
    if state["route"] != "verify":
        raise ValueError("Verification requires route=verify")
    native = native if native is not None else load_native_controller()
    stats = dict(state["stats"])
    history = deepcopy(state["history"])
    step = stats.get("controller_calls", 0)

    def bump(name):
        stats[name] = stats.get(name, 0) + 1

    def stop(reason):
        return {**stop_update(reason), "stats": stats, "history": history}

    try:
        remaining_seconds(state, clock=clock)
        # Controller가 검사한 후보를 검증 직전 다시 확인한다.
        try:
            action = native.validate_action(deepcopy(state["action"]))
            if action["type"] != "final":
                raise ValueError("Verification requires a final action")
            answer, ids = action["answer"], action["evidence_ids"]
            if ABSTAIN in answer or not ids or any(i not in state["evidence"] for i in ids):
                raise ValueError("Answer must cite actually read evidence IDs")
        except (ValueError, TypeError, KeyError) as error:
            bump("invalid_actions")
            streak = state["invalid_streak"] + 1
            current = controller_request(state, native, clock=clock)["state"]
            history.append({"error": "invalid_evidence", "detail": str(error),
                            "available_chunk_ids": list(state["found"]),
                            "available_evidence_ids": list(state["evidence"]),
                            "allowed_actions": current["allowed_actions"],
                            "valid_formats": native.action_examples(current)})
            if streak >= state["limits"]["max_invalid"]:
                return {**stop("invalid_action_limit"), "invalid_streak": streak}
            return {"route": "controller", "action": None, "stats": stats,
                    "history": history, "invalid_streak": streak, "answer": ABSTAIN,
                    "final_ids": [], "verification": None, "reason": "",
                    "normal_termination": False}

        emit_progress(on_progress, "verification_started", step=step)
        result = backend.call("verify", {"question": state["question"], "answer": answer,
                              "documents": [deepcopy(state["evidence"][i]) for i in ids]},
                              backend_timeout(state, clock=clock))
        bump("verification_calls")
        remaining_seconds(state, clock=clock)
        try:
            passed = validate_verification(result, native)
        except ValueError:
            bump("backend_errors")
            emit_progress(on_progress, "verification_completed", step=step, passed=False)
            return stop("backend_error")
        emit_progress(on_progress, "verification_completed", step=step, passed=passed)
        if not passed:
            bump("verification_rejections")
            history.append({"action": deepcopy(action), "error": "answer_not_verified",
                            "verification": deepcopy(result)})
            return {"route": "controller", "action": None, "history": history,
                    "stats": stats, "invalid_streak": 0, "answer": ABSTAIN,
                    "final_ids": [], "verification": deepcopy(result), "reason": "",
                    "normal_termination": False}
        return {"route": "end", "action": None, "stats": stats, "answer": answer,
                "final_ids": list(ids), "verification": deepcopy(result),
                "reason": "answered", "normal_termination": True, "invalid_streak": 0}
    except TimeoutError:
        bump("timeouts")
        return stop("timeout")
    except native.BackendError:
        bump("backend_errors")
        return stop("backend_error")


def create_verify_node(backend, *, native=None, clock=time.monotonic, on_progress=None):
    """StateGraph에 등록할 단일 State 인자 검증 노드를 생성한다."""
    def node(state: AgentState) -> dict:
        return verify_node(state, backend, native=native, clock=clock,
                           on_progress=on_progress)
    return node


def self_test(native=None):
    """승인, 재판단, 근거 검증, 비정상 점수 및 시간 제한을 검사한다."""
    from unittest.mock import Mock

    native = native if native is not None else load_native_controller()
    limits = native.Limits(max_invalid=2)
    backend = Mock()
    events = []
    node = create_verify_node(backend, native=native, on_progress=events.append)
    text = "StoredIQ supports TLS 1.2."

    def fresh():
        state = create_initial_state("TLS?", limits)
        state["found"]["c1"] = {"chunk_id": "c1", "filename": "a.txt", "text": text}
        state["evidence"]["e1"] = {**state["found"]["c1"], "start": 0, "end": len(text)}
        state.update(route="verify", action={"type": "final", "answer": text,
                     "evidence_ids": ["e1"]}, stats={"controller_calls": 3})
        return state

    def scores(nli=1.0, yes=0.8, no=0.1, uncertain=0.1, passed=True):
        return {"passed": passed, "grounding": nli,
                "applicability": {"YES": yes, "NO": no, "UNCERTAIN": uncertain}}

    state = fresh()
    before = deepcopy(state)
    backend.call.return_value = scores()
    update = node(state)
    assert state == before
    assert update["route"] == "end" and update["reason"] == "answered"
    assert update["answer"] == text and update["final_ids"] == ["e1"]
    assert update["normal_termination"] and update["stats"]["verification_calls"] == 1
    operation, data, timeout = backend.call.call_args.args
    assert operation == "verify" and data == {"question": "TLS?", "answer": text,
                                             "documents": [state["evidence"]["e1"]]}
    assert 0 < timeout <= limits.call_timeout
    assert [e["event"] for e in events] == ["verification_started", "verification_completed"]
    assert events[-1]["passed"] is True
    for value in (scores(nli=native.NLI_THRESHOLD / 2, passed=False),
                  scores(yes=native.APP_THRESHOLD / 2, no=0.7, passed=False),
                  scores(yes=0.4, no=0.4, uncertain=0.2, passed=False),
                  scores(yes=0.4, no=0.1, uncertain=0.5, passed=False)):
        backend.call.return_value = value
        update = node(state)
        assert update["route"] == "controller" and update["answer"] == ABSTAIN
        assert not update["final_ids"] and not update["normal_termination"]
        assert update["stats"]["verification_rejections"] == 1
        assert update["history"][-1]["error"] == "answer_not_verified"
        assert events[-1]["passed"] is False
    print("Verified Answer / Verification Retry: PASS")

    backend.call.reset_mock()
    for ids in ([], ["c1"], ["missing"], ["e1", "e1"]):
        invalid = fresh()
        invalid["action"]["evidence_ids"] = ids
        update = node(invalid)
        assert update["route"] == "controller" and update["invalid_streak"] == 1
        assert update["answer"] == ABSTAIN and not update["final_ids"]
        invalid["invalid_streak"] = 1
        assert node(invalid)["reason"] == "invalid_action_limit"
    backend.call.assert_not_called()
    assert not fresh()["history"]
    print("Evidence Validation / Invalid Action Limit / State Isolation: PASS")

    for value in (scores(nli=float("nan")), scores(yes=1.1), scores(passed=False),
                  scores(nli=True), None):
        backend.call.return_value = value
        update = node(fresh())
        assert update["reason"] == "backend_error" and not update["normal_termination"]
        assert update["answer"] == ABSTAIN and not update["final_ids"]
    for error, reason in ((TimeoutError("test"), "timeout"),
                          (native.BackendError("test"), "backend_error")):
        backend.call.side_effect = error
        update = node(fresh())
        assert update["route"] == "end" and update["reason"] == reason
        assert not update["normal_termination"] and not update["final_ids"]
    expired = fresh()
    expired["started"] -= limits.question_timeout + 1
    backend.call.reset_mock()
    assert node(expired)["reason"] == "timeout"
    backend.call.assert_not_called()
    print("Invalid Scores / Timeout / Backend Failure: PASS")
    print("LangGraph Verification Node Self Test: OK")


def main():
    """자체 테스트 또는 실제 검색·문서 읽기·GPU 검증을 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    parser.add_argument("--answer")
    args = parser.parse_args()
    native = load_native_controller()
    if args.self_test:
        self_test(native)
        return 0
    if args.answer is None:
        parser.error("--question requires --answer")
    answer = native.text_arg(args.answer, "answer", 6000)
    if ABSTAIN in answer:
        parser.error("Provide a candidate answer to exercise GPU verification")
    limits = native.Limits()
    state = create_initial_state(args.question, limits)
    # 모델 시작 시간은 기존 Harness와 동일하게 질문 실행 시간에서 제외한다.
    backend = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        state = create_initial_state(args.question, limits)
        state.update(controller_node(state, backend, native=native))
        if state["route"] != "search":
            print("Controller did not select search; integration test incomplete.")
            return 1
        state.update(search_node(state, backend, native=native))
        if state["route"] != "controller" or not state["found"]:
            print("Search failed or returned no documents.")
            return 1
        # 검증 노드를 분리해 시험하므로 첫 검색 문서와 후보 답변을 직접 지정한다.
        chunk_id = next(iter(state["found"]))
        state.update(route="read_document", action={"type": "tool_call", "name": "read_document",
                     "arguments": {"chunk_id": chunk_id, "offset": 0, "max_chars": 6000}})
        state.update(read_document_node(state, native=native))
        if state["route"] != "controller" or not state["evidence"]:
            print("Read failed; integration test incomplete.")
            return 1
        state.update(route="verify", action={"type": "final", "answer": answer,
                     "evidence_ids": [next(iter(state["evidence"]))]})
        state.update(verify_node(state, backend, native=native))
        print(json.dumps({"answer": state["answer"], "reason": state["reason"],
                          "route": state["route"], "sources": [
                              {"evidence_id": i, **state["evidence"][i]} for i in state["final_ids"]],
                          "verification": state["verification"],
                          "normal_termination": state["normal_termination"],
                          "stats": state["stats"]}, ensure_ascii=False, indent=2))
        if state["stats"].get("verification_calls") == 1 and state["reason"] == "answered":
            print("LangGraph Verification Node Integration Test: OK")
            return 0
        print("Candidate not approved; inspect verification result.")
        return 1
    finally:
        backend.close()


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
