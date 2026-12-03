"""LangGraph의 기본 그래프 실행 구조를 검증한다.

테스트용 행동 선택 함수를 사용하여 상태 전달, 조건 분기, 반복 실행,
검증 실패 후 재판단, 정보 부족 거부 및 행동 횟수 제한을 확인한다.
실제 Qwen 모델, 검색 엔진, GPU는 사용하지 않는다.
"""

from __future__ import annotations

from importlib.metadata import version
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


Action = Literal["search", "read", "verify", "refuse", "stop"]
MAX_STEPS = 6
ABSTAIN = "INSUFFICIENT_INFORMATION"


class SmokeState(TypedDict):
    """그래프 노드 사이에 전달하는 테스트용 공유 상태."""

    scenario: str
    action: Action
    steps: int
    found: bool
    evidence: bool
    verification_attempts: int
    passed: bool
    answer: str
    reason: str
    history: list[str]


def controller(state: SmokeState) -> dict:
    """실제 LLM 대신 테스트 조건에 따라 다음 행동을 결정한다."""
    if state["steps"] >= MAX_STEPS:
        return {"action": "stop"}

    if state["scenario"] == "refuse":
        action = "refuse"
    elif state["scenario"] == "loop" or not state["found"]:
        action = "search"
    elif not state["evidence"]:
        action = "read"
    else:
        action = "verify"

    return {"action": action, "steps": state["steps"] + 1}


def search(state: SmokeState) -> dict:
    """검색 성공을 모의하고 상태에 기록한다."""
    return {"found": True, "history": [*state["history"], "search"]}


def read_document(state: SmokeState) -> dict:
    """검색된 문서를 읽었다는 상태를 기록한다."""
    if not state["found"]:
        raise ValueError("Document must be found before reading")
    return {"evidence": True, "history": [*state["history"], "read"]}


def verify(state: SmokeState) -> dict:
    """근거를 확인하고 검증 성공 또는 실패를 모의한다."""
    if not state["evidence"]:
        raise ValueError("Evidence must be read before verification")
    attempts = state["verification_attempts"] + 1
    passed = state["scenario"] != "retry" or attempts > 1
    return {
        "verification_attempts": attempts,
        "passed": passed,
        "answer": "Example answer." if passed else "",
        "reason": "answered" if passed else "",
        "history": [*state["history"], "verify_pass" if passed else "verify_fail"],
    }


def refuse(state: SmokeState) -> dict:
    """정보 부족으로 답변을 거부하고 종료 상태를 기록한다."""
    return {"answer": ABSTAIN, "reason": "model_refused",
            "history": [*state["history"], "refuse"]}


def stop(state: SmokeState) -> dict:
    """행동 횟수 한도를 초과하지 않도록 실행을 종료한다."""
    return {"answer": ABSTAIN, "reason": "step_limit",
            "history": [*state["history"], "stop"]}


def route_action(state: SmokeState) -> Action:
    """Controller가 선택한 행동에 해당하는 노드로 분기한다."""
    return state["action"]


def route_verification(state: SmokeState) -> Literal["passed", "failed"]:
    """검증 통과 시 종료하고 실패 시 Controller로 돌아간다."""
    return "passed" if state["passed"] else "failed"


def build_graph():
    """노드와 간선을 등록하고 실행 가능한 그래프를 생성한다."""
    graph = StateGraph(SmokeState)
    graph.add_node("controller", controller)
    graph.add_node("search", search)
    graph.add_node("read", read_document)
    graph.add_node("verify", verify)
    graph.add_node("refuse", refuse)
    graph.add_node("stop", stop)

    graph.add_edge(START, "controller")
    graph.add_conditional_edges("controller", route_action, {
        "search": "search",
        "read": "read",
        "verify": "verify",
        "refuse": "refuse",
        "stop": "stop",
    })
    graph.add_edge("search", "controller")
    graph.add_edge("read", "controller")
    graph.add_conditional_edges("verify", route_verification, {
        "passed": END,
        "failed": "controller",
    })
    graph.add_edge("refuse", END)
    graph.add_edge("stop", END)
    return graph.compile()


def initial_state(scenario: str) -> SmokeState:
    """질문마다 독립적인 초기 상태를 생성한다."""
    return {
        "scenario": scenario,
        "action": "stop",
        "steps": 0,
        "found": False,
        "evidence": False,
        "verification_attempts": 0,
        "passed": False,
        "answer": "",
        "reason": "",
        "history": [],
    }


def self_test() -> None:
    """정상 경로, 재시도, 거부, 실행 제한 및 상태 격리를 검사한다."""
    graph = build_graph()
    config = {"recursion_limit": 4 * MAX_STEPS + 16}

    normal = graph.invoke(initial_state("normal"), config=config)
    assert normal["reason"] == "answered"
    assert normal["answer"] == "Example answer."
    assert normal["history"] == ["search", "read", "verify_pass"]
    assert normal["steps"] == 3
    print("Normal Path: PASS")

    retry = graph.invoke(initial_state("retry"), config=config)
    assert retry["reason"] == "answered"
    assert retry["history"] == ["search", "read", "verify_fail", "verify_pass"]
    assert retry["verification_attempts"] == 2 and retry["steps"] == 4
    print("Verification Retry: PASS")

    refused = graph.invoke(initial_state("refuse"), config=config)
    assert refused["reason"] == "model_refused" and refused["answer"] == ABSTAIN
    assert refused["history"] == ["refuse"]
    assert not refused["found"] and not refused["evidence"]
    print("Explicit Refusal / State Isolation: PASS")

    limited = graph.invoke(initial_state("loop"), config=config)
    assert limited["reason"] == "step_limit" and limited["answer"] == ABSTAIN
    assert limited["steps"] == MAX_STEPS
    assert limited["history"] == ["search"] * MAX_STEPS + ["stop"]
    print("Step Limit: PASS")

    print("LangGraph Smoke Test: OK")


if __name__ == "__main__":
    print(f"LangGraph: {version('langgraph')}")
    print(f"LangChain Core: {version('langchain-core')}")
    self_test()
