"""MCP Agent의 요청별 실행 예산 및 읽기 전용 도구 권한을 관리한다.

모델 실행과 최종 근거 검증은 외부 실행기가 담당한다. 한 질문에 한 세션을
사용하며, 서버 호출 이후 오류가 발생하면 요청을 중단하고 세션을 폐기한다.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from dataclasses import dataclass
import json
import math
import time

from .mcp_controller import AGENT_TOOLS, build_request, validate_action
from .mcp_dispatcher import MCPToolDispatcher, DispatcherError, QUESTION, search_action, read_action, tool_action
from .mcp_session import open_tool_session


@dataclass(frozen=True)
class HarnessLimits:
    """Native V1의 기본 예산과 동일한 상한을 사용한다."""
    max_steps: int = 10
    max_tool_calls: int = 6
    max_invalid: int = 3
    call_timeout: float = 90.0
    question_timeout: float = 300.0

    def __post_init__(self):
        for name, maximum in (("max_steps", 10), ("max_tool_calls", 6), ("max_invalid", 3)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"Invalid {name}")
        for name, maximum in (("call_timeout", 90), ("question_timeout", 300)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 < value <= maximum:
                raise ValueError(f"Invalid {name}")


class HarnessStopped(RuntimeError):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class ActionRejected(ValueError):
    """실행 전 차단된 행동. 예산이 남아 있으면 다시 판단할 수 있다."""


class MCPHarness:
    """한 asyncio task에서 요청 하나를 순차적으로 제어한다.

    read_only_tools는 서버 설명이나 모델 판단으로 부여되는 권한이 아니다.
    운영자가 검토한 도구만 지정한다. 변경/삭제/공유 도구의 승인 시스템은
    아직 구현하지 않으므로 그러한 도구는 등록하지 않는다.
    """

    def __init__(self, question, session, *, limits=None, read_only_tools=AGENT_TOOLS, clock=time.monotonic):
        if isinstance(read_only_tools, str):
            raise ValueError("Expected a collection of reviewed read-only tools")
        self._allowed = frozenset(read_only_tools)
        if not self._allowed or not all(isinstance(x, str) and x for x in self._allowed):
            raise ValueError("Invalid read-only tool policy")
        self.limits = HarnessLimits() if limits is None else limits
        if not isinstance(self.limits, HarnessLimits):
            raise ValueError("Expected HarnessLimits")
        self._clock = clock
        self._started = clock()
        self._owner = asyncio.current_task()
        self._dispatcher = MCPToolDispatcher(question, session, enabled_tools=self._allowed)
        self.registry = self._dispatcher.registry
        self._question = self._dispatcher.request()["question"]
        self._history = []
        self._seen = set()
        self._invalid_streak = 0
        self._pending = False
        self._stopped = None
        self._candidate = None
        self._stats = dict(controller_calls=0, tool_calls=0, tool_executions=0,
                           invalid_actions=0, repeated_calls=0, timeouts=0,
                           backend_errors=0, verification_rejections=0)

    def _check_owner(self):
        if asyncio.current_task() is not self._owner:
            raise RuntimeError("Use harness from its owning asyncio task")

    def stop(self, reason):
        self._check_owner()
        if self._stopped is None:
            self._stopped = reason
        self._pending = False
        self._candidate = None
        raise HarnessStopped(self._stopped)

    def remaining_seconds(self):
        self._check_owner()
        if self._stopped is not None:
            raise HarnessStopped(self._stopped)
        remaining = self.limits.question_timeout - (self._clock() - self._started)
        if remaining <= 0:
            self._stats["timeouts"] += 1
            self.stop("timeout")
        return remaining

    def call_timeout(self):
        """외부 모델/검증 실행기도 이 제한을 적용해야 한다."""
        return min(self.limits.call_timeout, self.remaining_seconds())

    @property
    def remaining_tool_calls(self):
        return max(0, self.limits.max_tool_calls - self._stats["tool_calls"])

    def snapshot(self):
        self._check_owner()
        return {**self._dispatcher.snapshot(), "history": deepcopy(self._history),
                "stats": dict(self._stats), "reason": self._stopped,
                "invalid_streak": self._invalid_streak}

    def request(self):
        self.remaining_seconds()
        state = self.snapshot()
        return build_request(self._question, self.registry, found=state["found"],
                             evidence=state["evidence"], history=state["history"],
                             enabled_tools=self._allowed, remaining_tool_calls=self.remaining_tool_calls)

    def begin_step(self):
        """Controller 호출 직전에 한 단계의 예산을 예약한다."""
        self.remaining_seconds()
        if self._pending or self._candidate is not None:
            raise RuntimeError("Previous step or candidate is still pending")
        if self._stats["controller_calls"] >= self.limits.max_steps:
            self.stop("step_limit")
        self._stats["controller_calls"] += 1
        self._pending = True
        return self.request()

    def _consume_step(self):
        self.remaining_seconds()
        if not self._pending:
            raise RuntimeError("Call begin_step before submitting an action")
        self._pending = False

    def _invalid(self, reason):
        self._stats["invalid_actions"] += 1
        self._invalid_streak += 1
        self._history.append({"error": "invalid_action", "observation": {"ok": False, "reason": reason}})
        if self._invalid_streak >= self.limits.max_invalid:
            self.stop("invalid_action_limit")
        raise ActionRejected(reason)

    def reject_plan(self):
        """Controller의 파싱/행동 생성 실패도 실행 예산에 반영한다."""
        self._consume_step()
        self._invalid("Invalid controller output")

    async def dispatch(self, action):
        """한 단계당 한 도구 요청. 중복/잘못된 요청도 도구 예산을 사용한다."""
        self._consume_step()
        budget = self.remaining_tool_calls
        if budget <= 0:
            self.stop("tool_limit")
        request = self.request()
        self._stats["tool_calls"] += 1
        try:
            action = validate_action(action, request, self.registry)
            if action["type"] != "tool_call" or action["name"] not in self._allowed:
                raise ValueError("Tool action not permitted")
            key = json.dumps([action["name"], action["arguments"]], sort_keys=True,
                             ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (ValueError, TypeError, KeyError):
            self._invalid("Invalid or disallowed tool action")
        if key in self._seen:
            self._stats["repeated_calls"] += 1
            self._invalid_streak = 0
            self._history.append({"action": deepcopy(action), "error": "duplicate_tool_call",
                                  "observation": {"ok": False, "reason": "duplicate_tool_call"}})
            raise ActionRejected("Duplicate tool call")
        self._seen.add(key)
        # 이전 예산을 전달해야 마지막 허용 도구 호출도 실행할 수 있다.
        try:
            result = await self._dispatcher.dispatch(action, remaining_tool_calls=budget,
                                                     timeout=self.call_timeout())
        except TimeoutError:
            self._stats["timeouts"] += 1
            self.stop("timeout")
        except asyncio.CancelledError:
            self._stopped = "cancelled"
            raise
        except DispatcherError:
            self._stats["backend_errors"] += 1
            self.stop("backend_error")
        except ValueError:
            self._invalid("Tool request violates document or evidence policy")
        self._stats["tool_executions"] += 1
        self.remaining_seconds()
        self._invalid_streak = 0
        self._history.append({"action": deepcopy(action), "observation": deepcopy(result)})
        return result

    def final_candidate(self, action):
        """실제로 읽은 근거를 참조하는 후보만 허용한다. 검증/승인은 하지 않는다."""
        self._consume_step()
        try:
            candidate = validate_action(action, self.request(), self.registry)
            if candidate["type"] != "final":
                raise ValueError("Expected final action")
        except (ValueError, TypeError, KeyError):
            self._invalid("Invalid final candidate")
        self._invalid_streak = 0
        self._candidate = deepcopy(candidate)
        return deepcopy(candidate)

    def reject_verification(self):
        """외부 검증기가 후보를 거절하면 같은 예산으로 재판단한다."""
        self.remaining_seconds()
        if self._candidate is None:
            raise RuntimeError("No pending candidate")
        self._candidate = None
        self._stats["verification_rejections"] += 1
        self._history.append({"error": "answer_not_verified", "observation": {"ok": False}})


async def _expect(error, operation, reason=None):
    try:
        result = operation()
        if asyncio.iscoroutine(result):
            await result
    except error as exc:
        if reason is not None:
            assert getattr(exc, "reason", None) == reason
        return
    raise AssertionError(f"Expected {error.__name__}")


async def fixture_test():
    """모의 MCP 세션으로 권한, 예산, 시간 및 후보 정책을 확인한다."""
    class FakeSession:
        tool_names = ("echo", "delete")

        def __init__(self):
            self.calls = []
            self.failure = None

        def tool_schemas(self):
            return [{"name": name, "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"], "additionalProperties": False},
                     "outputSchema": {"type": "object"}} for name in self.tool_names]

        async def call_tool(self, name, arguments, *, timeout=None):
            self.calls.append(name)
            assert 0 < timeout <= 90
            if self.failure:
                raise self.failure
            return deepcopy(arguments)

    def setup(**kwargs):
        session = FakeSession()
        return session, MCPHarness(QUESTION, session, read_only_tools={"echo"}, **kwargs)

    echo = tool_action("echo", {"text": "a"})
    session, h = setup(limits=HarnessLimits(max_steps=4, max_tool_calls=3))
    assert h.begin_step()["allowed_actions"] == ["echo", "refuse"]
    await _expect(ActionRejected, lambda: h.dispatch(tool_action("delete", {"text": "a"})))
    assert not session.calls
    h.begin_step()
    assert await h.dispatch(echo) == {"text": "a"}
    h.begin_step()
    await _expect(ActionRejected, lambda: h.dispatch(echo))
    assert session.calls == ["echo"] and h.remaining_tool_calls == 0
    assert h.begin_step()["allowed_actions"] == ["refuse"]
    assert h.final_candidate({"type": "final", "answer": "INSUFFICIENT_INFORMATION", "evidence_ids": []})["answer"] == "INSUFFICIENT_INFORMATION"
    stats = h.snapshot()["stats"]
    assert stats["tool_calls"] == 3 and stats["repeated_calls"] == 1 and stats["tool_executions"] == 1
    print("Permission / Duplicate / Tool Budget: PASS")

    _, h = setup(limits=HarnessLimits(max_steps=1))
    h.begin_step()
    await h.dispatch(echo)
    await _expect(HarnessStopped, h.begin_step, "step_limit")
    _, h = setup(limits=HarnessLimits(max_invalid=2))
    h.begin_step()
    await _expect(ActionRejected, h.reject_plan)
    h.begin_step()
    await _expect(HarnessStopped, h.reject_plan, "invalid_action_limit")
    _, h = setup()
    h.begin_step()
    await _expect(ActionRejected, lambda: h.final_candidate({"type": "final", "answer": "bad", "evidence_ids": ["fake"]}))
    assert not h.snapshot()["evidence"]
    print("Step / Invalid Limit / Unread Evidence Blocking: PASS")

    now = [0.0]
    _, h = setup(clock=lambda: now[0], limits=HarnessLimits(question_timeout=5))
    assert h.call_timeout() == 5
    now[0] = 5
    await _expect(HarnessStopped, h.begin_step, "timeout")
    for failure, reason in ((TimeoutError(), "timeout"), (RuntimeError(), "backend_error")):
        session, h = setup()
        session.failure = failure
        h.begin_step()
        await _expect(HarnessStopped, lambda: h.dispatch(echo), reason)
        await _expect(HarnessStopped, h.begin_step, reason)
    _, fresh = setup()
    assert fresh.snapshot()["history"] == [] and fresh.remaining_tool_calls == 6
    print("Deadline / Backend Failure / Request Isolation: PASS")
    print("MCP Harness Fixture Test: OK")


async def self_test():
    async with open_tool_session(allowed_tools={"echo", "add"}) as session:
        h = MCPHarness(QUESTION, session, read_only_tools={"echo"})
        assert h.begin_step()["allowed_actions"] == ["echo", "refuse"]
        await _expect(ActionRejected, lambda: h.dispatch(tool_action("add", {"a": 1, "b": 2})))
        h.begin_step()
        assert await h.dispatch(tool_action("echo", {"text": "test"})) == {"text": "test"}
        h.begin_step()
        await _expect(ActionRejected, lambda: h.dispatch(tool_action("echo", {"text": "test"})))
        assert h.snapshot()["stats"]["tool_executions"] == 1
    print("Live Permission / Generic Invocation / Duplicate Blocking: PASS")
    print("MCP Harness Self Test: OK")


async def read_test():
    async with open_tool_session(allowed_tools=AGENT_TOOLS) as session:
        h = MCPHarness(QUESTION, session)
        h.begin_step()
        row = (await h.dispatch(search_action()))["results"][0]
        h.begin_step()
        read = await h.dispatch(read_action(row["chunk_id"]))
        request = h.begin_step()
        assert read["evidence_id"] in request["evidence"]
        candidate = h.final_candidate({"type": "final", "answer": "StoredIQ supports TLS 1.2.",
                                       "evidence_ids": [read["evidence_id"]]})
        assert candidate["evidence_ids"] == [read["evidence_id"]]
        h.reject_verification()
        assert h.begin_step()["history"][-1]["error"] == "answer_not_verified"
        await _expect(ActionRejected, lambda: h.dispatch(search_action()))
        assert h.snapshot()["stats"]["tool_executions"] == 2
        print("Search / Read / Candidate / Verification Retry / Duplicate: PASS")
        print(f"Source: {read['filename']} / {read['chunk_id']}")
    print("MCP Harness Integration Test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-test", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--read-test", action="store_true")
    args = parser.parse_args()
    asyncio.run(fixture_test() if args.fixture_test else self_test() if args.self_test else read_test())


if __name__ == "__main__":
    main()
