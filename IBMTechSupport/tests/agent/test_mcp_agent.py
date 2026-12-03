"""MCP + LangGraph Agent 회귀 테스트 및 실제 GPU 통합 검사.

기본 실행은 실제 StateGraph와 모의 MCP/모델 백엔드를 사용한다.
--gpu-test는 실제 MCP 서버 및 Qwen/NLI 모델로 순차 실행한다.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import multiprocessing as mp
import re
import sys
import unittest

from IBMTechSupport.integrations.mcp.mcp_pipeline import (
    ABSTAIN, QUESTION, TEXT, SEARCH, REFUSE, PASS, FAIL,
    ModelWorker, ScriptedBackend, fake_session, run_agent,
    validate_verification,
)
from IBMTechSupport.integrations.mcp.mcp_harness import HarnessLimits


class ActionBackend(ScriptedBackend):
    """정해진 행동을 강제로 반환하여 잘못된 모델 출력도 검사한다."""

    def __init__(self, actions):
        super().__init__()
        self.custom_actions = iter(actions)

    async def call(self, operation, data, timeout):
        if operation != "plan":
            raise AssertionError("Unexpected verification call")
        self.calls.append(operation)
        return deepcopy(next(self.custom_actions))


class MCPAgentTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, backend, **kwargs):
        return await run_agent(QUESTION, backend, session_factory=fake_session, **kwargs)

    def assert_blocked(self, result, reason, normal=False):
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["answer"], ABSTAIN)
        self.assertEqual(result["sources"], [])
        self.assertIsNone(result["verification"])
        self.assertIs(result["normal_termination"], normal)

    async def test_verified_answer(self):
        events = []
        backend = ScriptedBackend()
        result = await self.execute(backend, on_progress=events.append)
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["answer"], TEXT)
        self.assertTrue(result["normal_termination"])
        self.assertTrue(validate_verification(result["verification"]))
        self.assertEqual(result["sources"][0]["evidence_id"], "e1")
        self.assertEqual(result["stats"]["controller_calls"], 3)
        self.assertEqual(result["stats"]["tool_executions"], 2)
        self.assertEqual(backend.calls, ["plan", "plan", "plan", "verify"])
        self.assertEqual(events[-1]["event"], "verification_completed")
        self.assertIs(events[-1]["passed"], True)
        self.assertTrue(all("answer" not in event and "candidate" not in event for event in events))

    async def test_explicit_refusal(self):
        backend = ScriptedBackend(actions=("refuse",))
        self.assert_blocked(await self.execute(backend), "model_refused", True)
        self.assertEqual(backend.calls, ["plan"])

    async def test_preview_is_not_evidence(self):
        candidate = {"type": "final", "answer": TEXT, "evidence_ids": ["c1"]}
        backend = ActionBackend([SEARCH, candidate, REFUSE])
        result = await self.execute(backend)
        self.assert_blocked(result, "model_refused", True)
        self.assertEqual(result["stats"]["invalid_actions"], 1)
        self.assertEqual(result["stats"]["tool_executions"], 1)
        self.assertNotIn("verify", backend.calls)

    async def test_unsearched_document_blocked(self):
        read = {"type": "tool_call", "name": "read_document", "arguments": {
            "chunk_id": "missing", "offset": 0, "max_chars": 6000}}
        result = await self.execute(ActionBackend([SEARCH, read, REFUSE]))
        self.assert_blocked(result, "model_refused", True)
        self.assertEqual(result["stats"]["tool_executions"], 1)
        self.assertEqual(result["stats"]["invalid_actions"], 1)

    async def test_disallowed_tool_blocked(self):
        action = {"type": "tool_call", "name": "delete", "arguments": {"id": "c1"}}
        result = await self.execute(ActionBackend([action, REFUSE]))
        self.assert_blocked(result, "model_refused", True)
        self.assertEqual(result["stats"]["tool_executions"], 0)
        self.assertEqual(result["stats"]["invalid_actions"], 1)

    async def test_duplicate_blocked(self):
        result = await self.execute(ScriptedBackend(actions=("search", "search", "refuse")))
        self.assert_blocked(result, "model_refused", True)
        self.assertEqual(result["stats"]["tool_calls"], 2)
        self.assertEqual(result["stats"]["tool_executions"], 1)
        self.assertEqual(result["stats"]["repeated_calls"], 1)

    async def test_verification_retry(self):
        events = []
        result = await self.execute(ScriptedBackend((FAIL, PASS), ("search", "read", "final", "final")),
                                    on_progress=events.append)
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["stats"]["verification_rejections"], 1)
        self.assertEqual(result["stats"]["verification_calls"], 2)
        self.assertEqual([e["passed"] for e in events if e["event"] == "verification_completed"], [False, True])

    async def test_rejected_candidate_not_exposed(self):
        result = await self.execute(ScriptedBackend((FAIL,), ("search", "read", "final", "refuse")))
        self.assert_blocked(result, "model_refused", True)
        self.assertEqual(result["stats"]["verification_rejections"], 1)

    async def test_step_limit(self):
        result = await self.execute(ScriptedBackend(actions=("search",)), limits=HarnessLimits(max_steps=1))
        self.assert_blocked(result, "step_limit")
        self.assertEqual(result["stats"]["controller_calls"], 1)

    async def test_tool_limit(self):
        result = await self.execute(ScriptedBackend(actions=("search", "search")),
                                    limits=HarnessLimits(max_tool_calls=1))
        self.assert_blocked(result, "tool_limit")
        self.assertEqual(result["stats"]["tool_executions"], 1)

    async def test_invalid_limit(self):
        result = await self.execute(ActionBackend([{}, {}, {}]))
        self.assert_blocked(result, "invalid_action_limit")
        self.assertEqual(result["stats"]["invalid_actions"], 3)

    async def test_model_timeout(self):
        self.assert_blocked(await self.execute(ScriptedBackend(actions=("timeout",))), "timeout")

    async def test_invalid_verification(self):
        for scores in ({**PASS, "grounding": float("nan")}, {**FAIL, "passed": True}):
            with self.subTest(scores=scores):
                self.assert_blocked(await self.execute(ScriptedBackend((scores,))), "backend_error")

    async def test_session_cleanup_and_request_isolation(self):
        lifecycle = []

        @asynccontextmanager
        async def tracked_session(**kwargs):
            lifecycle.append("open")
            try:
                async with fake_session(**kwargs) as session:
                    yield session
            finally:
                lifecycle.append("close")

        class IsolationBackend(ScriptedBackend):
            async def call(self, operation, data, timeout):
                if not self.calls:
                    if data["found"] or data["evidence"] or data["history"]:
                        raise AssertionError("Previous request state leaked")
                return await super().call(operation, data, timeout)

        first = await run_agent(QUESTION, ScriptedBackend(), session_factory=tracked_session)
        second = await run_agent(QUESTION, IsolationBackend(actions=("refuse",)), session_factory=tracked_session)
        self.assertEqual(first["reason"], "answered")
        self.assert_blocked(second, "model_refused", True)
        self.assertEqual(second["stats"]["tool_executions"], 0)
        self.assertEqual(lifecycle, ["open", "close", "open", "close"])


def require(condition, message):
    if not condition:
        raise AssertionError(message)


async def gpu_test():
    """실제 모델 워커를 재사용하되 질문마다 새 MCP 연결을 생성한다."""
    worker = ModelWorker()
    cases = [(QUESTION, True), ("Does StoredIQ support TLS 1.5?", False), (QUESTION, True)]
    failures = []
    try:
        await worker.start()
        for index, (question, known) in enumerate(cases, 1):
            result = await run_agent(question, worker)
            print(json.dumps({"case": index, "question": question, "reason": result["reason"],
                              "answer": result["answer"], "sources": [s["filename"] for s in result["sources"]],
                              "verification": result["verification"], "stats": result["stats"],
                              "seconds": result["seconds"]}, ensure_ascii=False, indent=2), flush=True)
            try:
                require(result["normal_termination"] is True, "Abnormal termination")
                if known:
                    require(result["reason"] == "answered", "Known-answer question refused")
                    require(re.search(r"TLS\s*(?:v\s*)?1\.2", result["answer"], re.I), "Expected TLS 1.2 reference missing")
                    require(bool(result["sources"]), "Missing sources")
                    require(validate_verification(result["verification"]), "Verification did not pass")
                    require(any(s["filename"] == "swg21998312.txt" for s in result["sources"]), "Expected source not selected")
                else:
                    # 이 회귀 사례는 문서에 없는 버전에 대한 엄격한 거부 정책을 평가한다.
                    require(result["reason"] == "model_refused", "Expected refusal for unsupported version test")
                    require(result["answer"] == ABSTAIN and not result["sources"] and result["verification"] is None,
                            "Invalid refusal contract")
                print(f"GPU case {index}: PASS", flush=True)
            except (AssertionError, ValueError, TypeError, KeyError) as exc:
                failures.append((index, str(exc)))
                print(f"GPU case {index}: FAIL ({exc})", flush=True)
    finally:
        worker.close()
    print(f"MCP GPU Regression: {len(cases) - len(failures)}/{len(cases)} PASS")
    return int(bool(failures))


if __name__ == "__main__":
    mp.freeze_support()
    if sys.argv[1:] == ["--gpu-test"]:
        raise SystemExit(asyncio.run(gpu_test()))
    unittest.main(verbosity=2)
