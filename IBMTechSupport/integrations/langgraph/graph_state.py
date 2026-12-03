"""LangGraph Agent의 공유 실행 상태와 초기화 규칙을 정의한다.

기존 V1 Harness의 실행 제한과 검색·근거·행동 기록 구조를 유지한다.
그래프 상태에는 데이터만 저장하며 모델 프로세스와 GPU 객체는 포함하지 않는다.
각 요청은 독립적인 상태를 생성한다. 실제 노드와 그래프 연결은 후속 단계에서 구현한다.
"""

from __future__ import annotations

import argparse
import sys
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, TypedDict


ROOT = Path(__file__).resolve().parents[2]
ABSTAIN = "INSUFFICIENT_INFORMATION"
Route = Literal["controller", "search", "read_document", "verify", "refuse", "end"]


class LimitState(TypedDict):
    """기존 V1 실행 제한의 데이터 표현."""

    max_steps: int
    max_tool_calls: int
    max_invalid: int
    max_evidence_chars: int
    call_timeout: float
    question_timeout: float
    startup_timeout: float


class SearchDocument(TypedDict):
    """검색 엔진에서 반환한 문서."""

    chunk_id: str
    filename: str
    text: str


class EvidenceDocument(SearchDocument):
    """실제로 읽은 문서 범위."""

    start: int
    end: int


class AgentState(TypedDict):
    """StateGraph의 노드 사이에서 전달하는 요청별 상태."""

    question: str
    limits: LimitState
    started: float
    found: dict[str, SearchDocument]
    evidence: dict[str, EvidenceDocument]
    history: list[dict[str, Any]]
    seen: list[str]
    stats: dict[str, int]
    invalid_streak: int
    action: dict[str, Any] | None
    route: Route
    answer: str
    final_ids: list[str]
    verification: dict[str, Any] | None
    reason: str
    normal_termination: bool


def load_native_controller():
    """기존 V1 Controller 모듈을 재사용한다."""
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from agent import agent_tool_calling

    return agent_tool_calling


def create_initial_state(question, limits=None, *, clock=time.monotonic) -> AgentState:
    """질문마다 새로운 상태와 실행 예산을 생성한다."""
    if not isinstance(question, str) or not question.strip() or len(question) > 6000:
        raise ValueError("question must be a nonempty string of at most 6000 characters")
    if limits is None:
        limits = load_native_controller().Limits()
    limits.validate()
    return {
        "question": question.strip(),
        "limits": asdict(limits),
        "started": clock(),
        "found": {},
        "evidence": {},
        "history": [],
        "seen": [],
        "stats": {},
        "invalid_streak": 0,
        "action": None,
        "route": "controller",
        "answer": ABSTAIN,
        "final_ids": [],
        "verification": None,
        "reason": "",
        "normal_termination": False,
    }


def remaining_seconds(state: AgentState, *, clock=time.monotonic) -> float:
    """요청의 남은 실행 시간을 계산한다."""
    remaining = state["limits"]["question_timeout"] - (clock() - state["started"])
    if remaining <= 0:
        raise TimeoutError("Question deadline exceeded")
    return remaining


def backend_timeout(state: AgentState, *, clock=time.monotonic) -> float:
    """개별 호출 제한과 전체 요청의 남은 시간 중 작은 값을 반환한다."""
    return min(state["limits"]["call_timeout"], remaining_seconds(state, clock=clock))


def remaining_tool_calls(state: AgentState) -> int:
    """남은 도구 요청 예산을 반환한다. 중복 요청도 예산에 포함한다."""
    return max(0, state["limits"]["max_tool_calls"] - state["stats"].get("tool_requests", 0))


def remaining_evidence_chars(state: AgentState) -> int:
    """실제 읽은 근거의 남은 문자 예산을 계산한다."""
    used = sum(len(doc["text"]) for doc in state["evidence"].values())
    return max(0, state["limits"]["max_evidence_chars"] - used)


def increment_stat(state: AgentState, name: str, amount: int = 1) -> dict[str, int]:
    """원본 상태를 변경하지 않고 새로운 통계 값을 반환한다."""
    stats = dict(state["stats"])
    stats[name] = stats.get(name, 0) + amount
    return stats


def controller_request(state: AgentState, native=None, *, clock=time.monotonic) -> dict:
    """그래프 상태를 기존 Qwen Controller 입력 형식으로 변환한다."""
    remaining_seconds(state, clock=clock)
    native = native if native is not None else load_native_controller()
    current = native.action_state(state["found"], state["evidence"], remaining_tool_calls(state))
    return {
        "original_question": state["question"],
        "tools": deepcopy([tool for tool in native.TOOLS if tool["name"] in current["allowed_actions"]]),
        "state": current,
        "history": deepcopy(state["history"]),
        "remaining_tool_calls": current["remaining_tool_calls"],
    }


def stop_update(reason: str) -> dict:
    """실행 실패 시 후보 답변과 출처가 노출되지 않도록 종료 상태를 만든다."""
    if not reason or reason in {"answered", "model_refused"}:
        raise ValueError("Expected a failure reason")
    return {
        "route": "end", "action": None, "answer": ABSTAIN,
        "final_ids": [], "verification": None, "reason": reason,
        "normal_termination": False,
    }


def self_test(native=None):
    """상태 초기화, 요청 격리, 실행 예산 및 Controller 입력을 검증한다."""
    native = native if native is not None else load_native_controller()
    now = [100.0]
    clock = lambda: now[0]
    limits = native.Limits(max_steps=2, max_tool_calls=3, max_evidence_chars=10,
                           call_timeout=3.0, question_timeout=10.0)
    first = create_initial_state("  question  ", limits, clock=clock)
    second = create_initial_state("other", limits, clock=clock)
    assert first["question"] == "question"
    assert first["route"] == "controller" and first["answer"] == ABSTAIN
    assert not first["normal_termination"]
    request = controller_request(first, native, clock=clock)
    assert request["state"]["allowed_actions"] == ["search", "refuse"]
    first["found"]["c1"] = {"chunk_id": "c1", "filename": "a.txt", "text": "0123456789"}
    first["stats"] = increment_stat(first, "tool_requests")
    assert remaining_tool_calls(first) == 2
    assert "read_document" in controller_request(first, native, clock=clock)["state"]["allowed_actions"]
    first["evidence"]["e1"] = {**first["found"]["c1"], "text": "0123", "start": 0, "end": 4}
    assert remaining_evidence_chars(first) == 6
    first["history"].append({"observation": {"ok": True}})
    request = controller_request(first, native, clock=clock)
    assert "final" in request["state"]["allowed_actions"]
    request["history"][0]["observation"]["ok"] = False
    assert first["history"][0]["observation"]["ok"] is True
    first["seen"].append("fingerprint")
    assert not any(second[key] for key in ("found", "evidence", "history", "seen", "stats"))
    first["limits"]["max_steps"] = 1
    assert second["limits"]["max_steps"] == 2
    print("State Schema / Request Isolation: PASS")

    assert backend_timeout(first, clock=clock) == 3.0
    now[0] = 108.0
    assert backend_timeout(first, clock=clock) == 2.0
    now[0] = 110.0
    try:
        backend_timeout(first, clock=clock)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Missing question timeout")
    assert increment_stat(second, "tool_requests") == {"tool_requests": 1}
    assert not second["stats"]
    assert stop_update("timeout")["final_ids"] == []
    assert not stop_update("timeout")["normal_termination"]
    for question in (None, " ", "x" * 6001):
        try:
            create_initial_state(question, limits, clock=clock)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid question accepted")
    print("Execution Budget / Deadline / Failure State: PASS")
    print("LangGraph Agent State Self Test: OK")


def main():
    """상태 관리 자체 테스트를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()


if __name__ == "__main__":
    main()
