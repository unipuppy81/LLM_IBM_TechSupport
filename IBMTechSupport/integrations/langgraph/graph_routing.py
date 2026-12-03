"""LangGraph Agent의 조건부 분기와 답변 거부 및 종료 규칙을 정의한다.

Controller가 선택한 행동과 도구·검증 노드의 실행 결과를 다음 노드로 연결한다.
기존 V1의 실행 제한과 검증 정책은 변경하지 않는다. 마지막 허용 행동에서
선택한 도구나 답변 검증도 실행할 수 있도록 단계 제한은 Controller에서 처리한다.
실제 StateGraph 등록 및 실행은 다음 통합 단계에서 수행한다.
"""

from __future__ import annotations

import argparse
import time
from copy import deepcopy
from typing import Literal

from .graph_state import ABSTAIN, AgentState, remaining_seconds, stop_update, increment_stat


# StateGraph의 조건부 Edge에 사용할 분기 키이다.
ControllerRoute = Literal["controller", "search", "read_document", "verify", "refuse", "end"]
ResultRoute = Literal["controller", "end"]


def validate_terminal_state(state: AgentState) -> None:
    """종료 상태에서 미검증 답변이나 잘못된 출처가 반환되지 않도록 검사한다."""
    if state["route"] != "end" or state["action"] is not None:
        raise ValueError("Invalid terminal route or pending action")
    reason = state["reason"]
    answer = state["answer"]
    ids = state["final_ids"]
    verification = state["verification"]
    normal = state["normal_termination"]

    if reason == "answered":
        if (normal is not True or not isinstance(answer, str) or not answer.strip()
                or ABSTAIN in answer or not ids or len(set(ids)) != len(ids)
                or any(i not in state["evidence"] for i in ids)
                or not isinstance(verification, dict)
                or verification.get("passed") is not True):
            raise ValueError("Unverified or inconsistent final answer")
    elif reason == "model_refused":
        if normal is not True or answer != ABSTAIN or ids or verification is not None:
            raise ValueError("Invalid refusal state")
    else:
        if not reason or normal is not False or answer != ABSTAIN or ids or verification is not None:
            raise ValueError("Invalid failure state")


def route_after_controller(state: AgentState) -> ControllerRoute:
    """Controller 실행 이후 행동에 대응하는 조건부 Edge 키를 반환한다."""
    route = state["route"]
    if route == "end":
        validate_terminal_state(state)
        return route
    if route == "controller":
        if state["action"] is not None:
            raise ValueError("Retry must not retain a pending action")
        return route

    action = state["action"]
    if not isinstance(action, dict):
        raise ValueError("Missing controller action")
    if route in ("search", "read_document"):
        if action.get("type") != "tool_call" or action.get("name") != route:
            raise ValueError("Tool action and route differ")
        return route
    if route in ("verify", "refuse"):
        if action.get("type") != "final":
            raise ValueError("Expected a final action")
        answer, ids = action.get("answer"), action.get("evidence_ids")
        if not isinstance(answer, str) or not answer.strip() or not isinstance(ids, list):
            raise ValueError("Invalid final action")
        if route == "refuse":
            if answer != ABSTAIN or ids:
                raise ValueError("Invalid refusal action")
        elif ABSTAIN in answer or not ids or any(i not in state["evidence"] for i in ids):
            raise ValueError("Verification requires read evidence")
        return route
    raise ValueError(f"Unknown controller route: {route!r}")


def route_after_tool(state: AgentState) -> ResultRoute:
    """검색 또는 문서 읽기 이후 Controller 복귀 또는 실패 종료를 선택한다."""
    route = state["route"]
    if route == "controller" and state["action"] is None:
        return route
    if route == "end":
        validate_terminal_state(state)
        if state["normal_termination"]:
            raise ValueError("A retrieval tool cannot approve a final answer")
        return route
    raise ValueError(f"Invalid tool result route: {route!r}")


def route_after_verify(state: AgentState) -> ResultRoute:
    """검증 결과에 따라 재판단 또는 종료를 선택한다."""
    route = state["route"]
    if route == "controller":
        if (state["action"] is not None or state["answer"] != ABSTAIN
                or state["final_ids"] or state["normal_termination"]):
            raise ValueError("Rejected candidate must not be exposed")
        return route
    if route == "end":
        validate_terminal_state(state)
        if state["reason"] == "model_refused":
            raise ValueError("Verification cannot create a model refusal")
        return route
    raise ValueError(f"Invalid verification route: {route!r}")


def refuse_node(state: AgentState, *, clock=time.monotonic) -> dict:
    """명시적인 정보 부족 거부를 검증하고 정상 종료 상태를 반환한다."""
    if state["route"] != "refuse" or route_after_controller(state) != "refuse":
        raise ValueError("Refusal node requires a valid refusal action")
    try:
        remaining_seconds(state, clock=clock)
    except TimeoutError:
        return {**stop_update("timeout"), "stats": increment_stat(state, "timeouts")}
    return {
        "route": "end", "action": None, "answer": ABSTAIN,
        "final_ids": [], "verification": None, "reason": "model_refused",
        "normal_termination": True,
    }


def create_refuse_node(*, clock=time.monotonic):
    """StateGraph에 등록할 단일 State 인자 거부 노드를 생성한다."""
    def node(state: AgentState) -> dict:
        return refuse_node(state, clock=clock)

    return node


def self_test():
    """분기, 거부, 종료 검증을 실제 모델 없이 확인한다."""
    state = {
        "route": "controller", "action": None, "answer": ABSTAIN,
        "final_ids": [], "verification": None, "reason": "",
        "normal_termination": False, "evidence": {"e1": {"text": "TLS 1.2"}},
        "stats": {"controller_calls": 10}, "limits": {"max_steps": 10, "question_timeout": 300.0},
        "started": 100.0,
    }
    original = deepcopy(state)

    def reject(fn, value):
        try:
            fn(value)
        except ValueError:
            return
        raise AssertionError("Invalid state accepted")

    assert route_after_controller(state) == "controller"
    for name in ("search", "read_document"):
        value = {**state, "route": name, "action": {"type": "tool_call", "name": name}}
        assert route_after_controller(value) == name
        reject(route_after_controller, {**value, "action": None})
        reject(route_after_controller, {**value, "action": {"type": "tool_call", "name": "unknown"}})
    candidate = {**state, "route": "verify", "action": {
        "type": "final", "answer": "TLS 1.2", "evidence_ids": ["e1"]}}
    # 마지막 Controller 호출에서 선택한 검증도 실행해야 한다.
    assert route_after_controller(candidate) == "verify"
    reject(route_after_controller, {**candidate, "evidence": {}})
    reject(route_after_controller, {**state, "route": "unknown"})
    assert route_after_tool(state) == "controller"
    assert route_after_verify(state) == "controller"
    reject(route_after_verify, {**state, "answer": "Rejected answer"})
    print("Controller / Tool / Verification Routing: PASS")

    refusal = {**state, "route": "refuse", "action": {
        "type": "final", "answer": ABSTAIN, "evidence_ids": []}}
    assert route_after_controller(refusal) == "refuse"
    update = create_refuse_node(clock=lambda: 101.0)(refusal)
    final = {**refusal, **update}
    validate_terminal_state(final)
    assert final["reason"] == "model_refused" and final["normal_termination"]
    reject(refuse_node, {**refusal, "action": {**refusal["action"], "evidence_ids": ["e1"]}})
    timeout = {**refusal, **refuse_node(refusal, clock=lambda: 400.0)}
    validate_terminal_state(timeout)
    assert timeout["reason"] == "timeout" and timeout["stats"]["timeouts"] == 1
    print("Explicit Refusal / Deadline: PASS")

    answered = {**state, "route": "end", "answer": "TLS 1.2", "final_ids": ["e1"],
                "verification": {"passed": True}, "reason": "answered", "normal_termination": True}
    assert route_after_verify(answered) == "end"
    for bad in ({"verification": None}, {"verification": {"passed": False}},
                {"final_ids": ["missing"]}, {"final_ids": []}, {"normal_termination": False}):
        reject(validate_terminal_state, {**answered, **bad})
    reject(route_after_tool, answered)
    for reason in ("step_limit", "tool_limit", "invalid_action_limit", "timeout", "backend_error"):
        failed = {**state, **stop_update(reason)}
        assert route_after_controller(failed) == "end"
        assert route_after_tool(failed) == "end"
        assert route_after_verify(failed) == "end"
        reject(validate_terminal_state, {**failed, "answer": "Unverified"})
    assert state == original
    print("Terminal State / Unverified Answer Blocking: PASS")
    print("LangGraph Conditional Routing Self Test: OK")


def main():
    """조건부 분기 자체 테스트를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()


if __name__ == "__main__":
    main()
