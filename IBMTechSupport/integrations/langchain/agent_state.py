"""LangChain Agent의 요청별 상태와 실행 제한을 관리한다.

기존 V1 Harness의 행동 횟수, 도구 호출 예산, 중복 호출 차단,
근거 길이 제한 및 시간 제한을 유지한다. 검색 및 읽기 도구를 감싸고
Qwen Controller에 실제 실행 결과와 현재 상태를 전달한다.
최종 답변 검증과 create_agent 실행 루프는 후속 단계에서 연결한다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from copy import deepcopy

from langchain_core.tools import tool

from .agent_model import load_native_controller
from .agent_read import ReadArguments, create_read_tool
from .agent_search import SearchArguments, create_search_tool


class ExecutionLimitError(RuntimeError):
    """Agent의 실행 한도에 도달했음을 나타낸다."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class AgentRequestState:
    """하나의 질문에 대한 상태를 소유한다. 요청 간 공유하지 않는다."""

    def __init__(self, question, backend, limits=None, *, clock=time.monotonic, on_progress=None):
        self.native = load_native_controller()
        self.question = self.native.text_arg(question, "question", 6000)
        self.backend = backend
        self.limits = limits if limits is not None else self.native.Limits()
        self.limits.validate()
        self.clock = clock
        self.on_progress = on_progress
        self.started = clock()
        self.found = {}
        self.evidence = {}
        self.history = []
        self.seen = set()
        self.stats = Counter()
        self.invalid_streak = 0
        self._search = create_search_tool(self.invoke_backend, self.found)
        self._read = create_read_tool(
            self.found, self.evidence, self.limits.max_evidence_chars,
        )

    def emit(self, event, **metadata):
        """후보 답변 및 문서 본문 없이 공개 진행 정보만 전달한다."""
        if self.on_progress is not None:
            try:
                self.on_progress({"event": event, **metadata})
            except Exception:
                # 관측 기능의 오류가 추론 정책에 영향을 주지 않도록 한다.
                pass

    def remaining_seconds(self):
        """질문 전체 제한 시간을 확인한다."""
        remaining = self.limits.question_timeout - (self.clock() - self.started)
        if remaining <= 0:
            raise TimeoutError("Question deadline exceeded")
        return remaining

    def invoke_backend(self, operation, data):
        """개별 호출과 질문 전체 시간 제한 중 작은 값을 적용한다."""
        timeout = min(self.limits.call_timeout, self.remaining_seconds())
        if operation == "verify":
            self.emit("verification_started", step=self.stats["controller_calls"])
        result = self.backend.call(operation, data, timeout)
        self.remaining_seconds()
        return result

    def request(self, messages=None):
        """실제 상태를 기존 Qwen Controller의 입력 형식으로 변환한다."""
        self.remaining_seconds()
        state = self.native.action_state(
            self.found, self.evidence,
            self.limits.max_tool_calls - self.stats["tool_requests"],
        )
        return {
            "original_question": self.question,
            "tools": deepcopy([
                item for item in self.native.TOOLS
                if item["name"] in state["allowed_actions"]
            ]),
            "state": state,
            "history": deepcopy(self.history),
            "remaining_tool_calls": state["remaining_tool_calls"],
        }

    def plan(self, data):
        """행동 선택 횟수를 제한하고 기존 모델 프로세스를 호출한다."""
        self.remaining_seconds()
        if self.stats["controller_calls"] >= self.limits.max_steps:
            raise ExecutionLimitError("step_limit")
        self.stats["controller_calls"] += 1
        self.emit("planning", step=self.stats["controller_calls"])
        return self.invoke_backend("plan", data)

    def record_invalid(self, detail, *, invalid_arguments=False):
        """잘못된 모델 판단을 기록하고 연속 실패 횟수를 제한한다."""
        self.stats["invalid_actions"] += 1
        if invalid_arguments:
            self.stats["invalid_arguments"] += 1
        self.invalid_streak += 1
        state = self.request()["state"]
        self.history.append({
            "error": "invalid_action", "detail": str(detail),
            "allowed_actions": state["allowed_actions"],
            "valid_formats": self.native.action_examples(state),
        })
        if self.invalid_streak >= self.limits.max_invalid:
            raise ExecutionLimitError("invalid_action_limit")

    def _observe(self, action, observation):
        """도구 실행 결과를 다음 Controller 입력에 포함한다."""
        self.history.append({"action": deepcopy(action), "observation": deepcopy(observation)})
        self.invalid_streak = 0
        return json.dumps(observation, ensure_ascii=False)

    def execute_tool(self, name, args):
        """도구 예산과 중복 호출을 검사한 후 기존 LangChain Tool을 실행한다."""
        self.remaining_seconds()
        action = self.native.validate_action({
            "type": "tool_call", "name": name, "arguments": deepcopy(args),
        })
        if self.stats["tool_requests"] >= self.limits.max_tool_calls:
            raise ExecutionLimitError("tool_limit")
        if name not in self.request()["state"]["allowed_actions"]:
            raise ValueError("Tool unavailable in current state")
        self.stats["tool_requests"] += 1
        canonical = deepcopy(action["arguments"])
        if name == "search":
            canonical["query"] = " ".join(canonical["query"].casefold().split())
        fingerprint = json.dumps([name, canonical], sort_keys=True)
        if fingerprint in self.seen:
            self.stats["repeated_calls"] += 1
            self.emit("tool_skipped", step=self.stats["controller_calls"],
                      tool=name, reason="repeated_call")
            return self._observe(action, {
                "ok": False, "error": "repeated_call",
                "detail": "Choose a different call or finish.",
            })
        self.seen.add(fingerprint)
        self.stats["tool_executions"] += 1
        try:
            selected = self._search if name == "search" else self._read
            step = self.stats["controller_calls"]
            self.emit("search_started" if name == "search" else "document_read_started", step=step)
            observation = json.loads(selected.invoke(action["arguments"]))
            self.remaining_seconds()
            self.stats["tool_successes"] += 1
            if name == "search":
                self.emit("search_completed", step=step, count=len(observation["results"]))
            else:
                self.emit("document_read_completed", step=step, evidence_id=observation["evidence_id"])
        except (ValueError, KeyError, self.native.BackendError) as error:
            self.stats["tool_errors"] += 1
            self.emit("tool_failed", step=self.stats["controller_calls"], tool=name)
            if name == "read_document" and isinstance(error, (ValueError, KeyError)):
                self.stats["invalid_arguments"] += 1
            observation = {"ok": False, "error": type(error).__name__, "detail": str(error)}
        # 시간 초과는 실패 관측값으로 바꾸지 않고 상위 실행기로 전파한다.
        return self._observe(action, observation)

    def create_tools(self):
        """create_agent에 등록할 실행 제한이 적용된 도구를 반환한다."""
        @tool("search", args_schema=SearchArguments)
        def search(query: str, strategy: str, top_k: int) -> str:
            """Search IBM documents. Change query or strategy if needed."""
            return self.execute_tool("search", {
                "query": query, "strategy": strategy, "top_k": top_k,
            })

        @tool("read_document", args_schema=ReadArguments)
        def read_document(chunk_id: str, offset: int, max_chars: int) -> str:
            """Read a chunk returned by search. Use next_offset to read more."""
            return self.execute_tool("read_document", {
                "chunk_id": chunk_id, "offset": offset, "max_chars": max_chars,
            })

        return [search, read_document]


def self_test():
    """가짜 백엔드와 시계로 상태 전환 및 실행 제한을 검증한다."""
    from unittest.mock import Mock

    native = load_native_controller()
    now = [100.0]
    backend = Mock()
    backend.call.return_value = [{
        "chunk_id": "c1", "filename": "test.txt", "text": "0123456789",
    }]
    limits = native.Limits(max_steps=2, max_tool_calls=4, max_invalid=2,
                           max_evidence_chars=4, call_timeout=3, question_timeout=10)
    state = AgentRequestState("test", backend, limits, clock=lambda: now[0])
    search, read = state.create_tools()
    args = {"query": "Test   TLS", "strategy": "hybrid", "top_k": 1}
    assert state.request()["state"]["allowed_actions"] == ["search", "refuse"]
    assert json.loads(search.invoke(args))["ok"]
    assert not state.evidence and "c1" in state.found
    backend.call.assert_called_once_with("search", args, 3)
    assert json.loads(search.invoke({**args, "query": "test tls"}))["error"] == "repeated_call"
    assert backend.call.call_count == 1
    result = json.loads(read.invoke({"chunk_id": "c1", "offset": 0, "max_chars": 4}))
    assert result["evidence_id"] == "e1" and result["text"] == "0123"
    assert "final" in state.request()["state"]["allowed_actions"]
    assert not json.loads(read.invoke({"chunk_id": "c1", "offset": 4, "max_chars": 1}))["ok"]
    assert len(state.evidence) == 1
    assert state.stats["tool_requests"] == 4 and state.stats["tool_executions"] == 3
    assert state.stats["tool_successes"] == 2 and state.stats["repeated_calls"] == 1
    assert state.request()["state"]["allowed_actions"] == ["final", "refuse"]

    def expect_limit(fn, reason):
        try:
            fn()
        except ExecutionLimitError as error:
            assert error.reason == reason
        else:
            raise AssertionError(f"Missing limit: {reason}")

    expect_limit(lambda: search.invoke(args), "tool_limit")
    assert len(state.history) == 4
    snapshot = state.request()
    snapshot["history"].clear()
    assert len(state.history) == 4

    now[0] = 108.0
    backend.call.return_value = {"raw": "fixture"}
    state.plan(state.request())
    backend.call.assert_called_with("plan", state.request(), 2.0)
    state.plan(state.request())
    expect_limit(lambda: state.plan(state.request()), "step_limit")

    isolated = AgentRequestState("other", backend, limits, clock=lambda: now[0])
    assert not isolated.found and not isolated.evidence and not isolated.history
    isolated.record_invalid("first")
    expect_limit(lambda: isolated.record_invalid("second"), "invalid_action_limit")
    assert isolated.stats["invalid_actions"] == 2
    now[0] = 110.0
    try:
        state.request()
    except TimeoutError:
        pass
    else:
        raise AssertionError("Missing question timeout")

    backend.call.side_effect = TimeoutError("worker stopped")
    fresh = AgentRequestState("timeout", backend, limits, clock=lambda: now[0])
    try:
        fresh.create_tools()[0].invoke(args)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Backend timeout swallowed")
    assert not fresh.history and not fresh.found
    print("LangChain Agent Request State Self Test: OK")


def main():
    """요청별 상태 및 실행 제한 자체 테스트를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()


if __name__ == "__main__":
    main()
