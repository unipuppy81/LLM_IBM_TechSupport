"""LangGraph V1 Agent의 실행 경로, 조건부 분기 및 요청별 실행 제한을 검증한다.

실제 StateGraph 실행기를 사용하되 Qwen과 검색 및 검증 백엔드는
테스트용 객체로 대체한다. GPU와 모델 파일 없이 반복 실행할 수 있다.
"""

from __future__ import annotations

import json
import unittest
from collections import deque
from copy import deepcopy

from IBMTechSupport.integrations.langgraph.graph_pipeline import build_graph, run_agent
from IBMTechSupport.integrations.langgraph.graph_state import (
    backend_timeout, create_initial_state, load_native_controller,
)
from IBMTechSupport.integrations.langgraph.graph_routing import validate_terminal_state


QUESTION = "Does StoredIQ support TLS 1.2?"
ANSWER = "StoredIQ 7.6.0.5 and above support TLS 1.2."
DOCUMENT = {"chunk_id": "c1", "filename": "test.txt", "text": ANSWER}
ACCEPTED = {
    "passed": True,
    "grounding": 0.9,
    "applicability": {"YES": 0.9, "NO": 0.05, "UNCERTAIN": 0.05},
}
REJECTED = {**ACCEPTED, "passed": False, "grounding": 0.0}


def search_action(query=QUESTION, strategy="hybrid", top_k=1):
    """검색 행동을 생성한다."""
    return {
        "type": "tool_call", "name": "search",
        "arguments": {"query": query, "strategy": strategy, "top_k": top_k},
    }


def read_action(chunk_id="c1", offset=0, max_chars=6000):
    """문서 읽기 행동을 생성한다."""
    return {
        "type": "tool_call", "name": "read_document",
        "arguments": {"chunk_id": chunk_id, "offset": offset, "max_chars": max_chars},
    }


def final_action(answer=ANSWER, ids=("e1",)):
    """최종 답변 행동을 생성한다."""
    return {"type": "final", "answer": answer, "evidence_ids": list(ids)}


class FixtureBackend:
    """모델 행동을 순서대로 반환하고 백엔드 호출을 기록한다."""

    def __init__(self, actions, scores=(), *, docs=None, failure=None):
        self.actions = deque(actions)
        self.scores = deque(scores)
        self.docs = [DOCUMENT] if docs is None else docs
        self.failure = failure
        self.calls = []

    def call(self, operation, data, timeout):
        self.calls.append((operation, deepcopy(data), timeout))
        if timeout <= 0:
            raise AssertionError("Nonpositive timeout")
        if operation == self.failure:
            raise TimeoutError("Fixture timeout")
        if operation == "plan":
            return {
                "raw": json.dumps(self.actions.popleft()),
                "finish_reason": "eos", "input_tokens": 10, "output_tokens": 5,
            }
        if operation == "search":
            return deepcopy(self.docs)
        if operation == "verify":
            return deepcopy(self.scores.popleft())
        raise AssertionError(f"Unexpected operation: {operation}")

    def inputs(self, operation):
        """특정 백엔드 호출의 입력 목록을 반환한다."""
        return [data for name, data, _ in self.calls if name == operation]


class TestLangGraphAgent(unittest.TestCase):
    """통합 실행기 및 요청 상태의 회귀 테스트를 수행한다."""

    def setUp(self):
        self.native = load_native_controller()
        self.refuse = final_action(self.native.ABSTAIN, ())

    def execute(self, actions, scores=(), limits=None, **kwargs):
        backend = FixtureBackend(actions, scores, **kwargs)
        return run_agent(QUESTION, backend, limits, native=self.native), backend

    def assert_abstain(self, result, reason, normal=False):
        self.assertEqual(result["answer"], self.native.ABSTAIN)
        self.assertEqual(result["reason"], reason)
        self.assertEqual(result["sources"], [])
        self.assertIs(result["normal_termination"], normal)

    def test_01_search_read_verify(self):
        result, backend = self.execute(
            [search_action(), read_action(), final_action()], [ACCEPTED],
        )
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["answer"], ANSWER)
        self.assertTrue(result["normal_termination"])
        self.assertEqual(result["sources"][0]["evidence_id"], "e1")
        self.assertEqual(result["sources"][0]["text"], ANSWER)
        self.assertEqual([name for name, _, _ in backend.calls],
                         ["plan", "search", "plan", "plan", "verify"])
        self.assertEqual(result["stats"]["tool_executions"], 2)

    def test_02_actual_observations(self):
        _, backend = self.execute(
            [search_action(), read_action(), final_action()], [ACCEPTED],
        )
        initial, searched, read = backend.inputs("plan")
        self.assertNotIn("read_document", initial["state"]["allowed_actions"])
        self.assertEqual(searched["state"]["available_chunk_ids"], ["c1"])
        self.assertEqual(searched["state"]["available_evidence_ids"], [])
        self.assertEqual(read["state"]["available_evidence_ids"], ["e1"])
        self.assertEqual(read["history"][-1]["observation"]["text"], ANSWER)
        self.assertEqual(backend.inputs("verify")[0]["documents"][0]["text"], ANSWER)

    def test_03_explicit_refusal(self):
        result, backend = self.execute([self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertFalse(backend.inputs("verify"))
        self.assertFalse(backend.inputs("search"))

    def test_04_preview_is_not_evidence(self):
        result, backend = self.execute([search_action(), final_action(ids=("c1",)), self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["invalid_actions"], 1)
        self.assertFalse(backend.inputs("verify"))

    def test_05_read_before_search(self):
        result, backend = self.execute([read_action(), self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["invalid_actions"], 1)
        self.assertFalse(backend.inputs("search"))

    def test_06_unknown_tool(self):
        invalid = {"type": "tool_call", "name": "unknown", "arguments": {}}
        result, backend = self.execute([invalid, self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["invalid_actions"], 1)
        self.assertEqual([name for name, _, _ in backend.calls], ["plan", "plan"])

    def test_07_invalid_search_arguments(self):
        result, backend = self.execute([search_action(top_k=True), self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["invalid_actions"], 1)
        self.assertFalse(backend.inputs("search"))

    def test_08_duplicate_search(self):
        result, backend = self.execute([search_action(), search_action("  " + QUESTION.upper()), self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["repeated_calls"], 1)
        self.assertEqual(result["stats"]["tool_requests"], 2)
        self.assertEqual(len(backend.inputs("search")), 1)

    def test_09_unknown_chunk(self):
        result, backend = self.execute([search_action(), read_action("missing"), self.refuse])
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["tool_errors"], 1)
        self.assertFalse(backend.inputs("verify"))

    def test_10_evidence_budget(self):
        result, backend = self.execute(
            [search_action(), read_action(), self.refuse],
            limits=self.native.Limits(max_evidence_chars=5),
        )
        self.assert_abstain(result, "model_refused", True)
        self.assertEqual(result["stats"]["tool_errors"], 1)
        self.assertEqual(backend.inputs("plan")[-1]["state"]["available_evidence_ids"], [])

    def test_11_verification_retry(self):
        result, backend = self.execute(
            [search_action(), read_action(), final_action(), final_action()],
            [REJECTED, ACCEPTED],
        )
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["stats"]["verification_rejections"], 1)
        self.assertEqual(len(backend.inputs("verify")), 2)
        self.assertEqual(backend.inputs("plan")[-1]["history"][-1]["error"], "answer_not_verified")

    def test_12_rejected_candidate_not_returned(self):
        result, _ = self.execute(
            [search_action(), read_action(), final_action()], [REJECTED],
            limits=self.native.Limits(max_steps=3),
        )
        self.assert_abstain(result, "step_limit")

    def test_13_invalid_action_limit(self):
        result, backend = self.execute([final_action()] * 3)
        self.assert_abstain(result, "invalid_action_limit")
        self.assertEqual(result["stats"]["invalid_actions"], 3)
        self.assertFalse(backend.inputs("verify"))

    def test_14_tool_budget(self):
        result, backend = self.execute(
            [search_action(), self.refuse], limits=self.native.Limits(max_tool_calls=1),
        )
        self.assert_abstain(result, "model_refused", True)
        state = backend.inputs("plan")[-1]["state"]
        self.assertEqual(state["remaining_tool_calls"], 0)
        self.assertNotIn("search", state["allowed_actions"])
        self.assertNotIn("read_document", state["allowed_actions"])

    def test_15_timeout(self):
        for operation in ("plan", "search", "verify"):
            with self.subTest(operation=operation):
                result, _ = self.execute(
                    [search_action(), read_action(), final_action()], [ACCEPTED], failure=operation,
                )
                self.assert_abstain(result, "timeout")

    def test_16_invalid_verification_scores(self):
        for scores in ({**ACCEPTED, "grounding": float("nan")},
                       {**ACCEPTED, "passed": False}):
            with self.subTest(scores=scores):
                result, _ = self.execute([search_action(), read_action(), final_action()], [scores])
                self.assert_abstain(result, "backend_error")

    def test_17_request_isolation(self):
        backend = FixtureBackend([search_action(), read_action(), final_action(), final_action(), self.refuse], [ACCEPTED])
        first = run_agent(QUESTION, backend)
        second = run_agent("Different question", backend)
        self.assertEqual(first["reason"], "answered")
        self.assert_abstain(second, "model_refused", True)
        self.assertEqual(second["stats"]["invalid_actions"], 1)
        self.assertEqual(len(backend.inputs("verify")), 1)
        initial = backend.inputs("plan")[3]
        self.assertEqual(initial["original_question"], "Different question")
        self.assertEqual(initial["state"]["available_evidence_ids"], [])
        self.assertEqual(initial["history"], [])

    def test_18_deadline_and_call_timeout(self):
        now = [0.0]
        limits = self.native.Limits(question_timeout=10, call_timeout=90)
        state = create_initial_state(QUESTION, limits, clock=lambda: now[0])
        now[0] = 8.0
        self.assertEqual(backend_timeout(state, clock=lambda: now[0]), 2.0)
        now[0] = 10.0
        with self.assertRaises(TimeoutError):
            backend_timeout(state, clock=lambda: now[0])

        # 백엔드 호출이 끝났더라도 요청 기한을 넘겼으면 답변을 승인하지 않는다.
        now[0] = 0.0
        backend = FixtureBackend([self.refuse])
        original = backend.call

        def slow_call(operation, data, timeout):
            response = original(operation, data, timeout)
            now[0] += 10.0
            return response

        backend.call = slow_call
        result = run_agent(QUESTION, backend, limits, clock=lambda: now[0])
        self.assert_abstain(result, "timeout")
        self.assertEqual(backend.calls[0][2], 10.0)

    def test_19_compiled_graph_terminal_state(self):
        # 실제 컴파일된 그래프를 직접 실행하여 공유 상태와 종료 경로를 확인한다.
        backend = FixtureBackend([search_action(), read_action(), final_action()], [ACCEPTED])
        initial = create_initial_state(QUESTION, self.native.Limits())
        original = deepcopy(initial)
        graph = build_graph(backend, native=self.native)
        state = graph.invoke(initial, config={"recursion_limit": 28})
        validate_terminal_state(state)
        self.assertEqual(state["route"], "end")
        self.assertIsNone(state["action"])
        self.assertEqual(state["final_ids"], ["e1"])
        self.assertEqual(state["evidence"]["e1"]["text"], ANSWER)
        self.assertEqual(initial, original)

    def test_20_last_allowed_action_can_verify(self):
        result, _ = self.execute(
            [search_action(), read_action(), final_action()], [ACCEPTED],
            limits=self.native.Limits(max_steps=3),
        )
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["stats"]["controller_calls"], 3)

    def test_21_duplicate_read(self):
        result, backend = self.execute(
            [search_action(), read_action(), read_action(), final_action()], [ACCEPTED],
        )
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["stats"]["repeated_calls"], 1)
        self.assertEqual(result["stats"]["tool_requests"], 3)
        self.assertEqual(result["stats"]["tool_executions"], 2)
        self.assertEqual(backend.inputs("plan")[-1]["state"]["available_evidence_ids"], ["e1"])

    def test_22_tool_budget_overrun(self):
        result, backend = self.execute(
            [search_action(), search_action()],
            limits=self.native.Limits(max_tool_calls=1),
        )
        self.assert_abstain(result, "tool_limit")
        self.assertEqual(len(backend.inputs("search")), 1)

    def test_23_verification_progress_order(self):
        # 검증 실패와 재시도 성공을 구분하고 미승인 답변을 이벤트에 노출하지 않는다.
        events = []
        backend = FixtureBackend(
            [search_action(), read_action(), final_action("Rejected candidate"), final_action()],
            [REJECTED, ACCEPTED],
        )
        result = run_agent(QUESTION, backend, on_progress=events.append)
        self.assertEqual(result["answer"], ANSWER)
        verification = [event for event in events if event["event"].startswith("verification_")]
        self.assertEqual([event["event"] for event in verification], [
            "verification_started", "verification_completed",
            "verification_started", "verification_completed",
        ])
        self.assertEqual([event["passed"] for event in verification
                          if event["event"] == "verification_completed"], [False, True])
        self.assertNotIn("Rejected candidate", json.dumps(events))

    def test_24_backend_failure(self):
        for operation in ("plan", "verify"):
            with self.subTest(operation=operation):
                backend = FixtureBackend([search_action(), read_action(), final_action()], [ACCEPTED])
                original = backend.call

                def broken_call(name, data, timeout):
                    if name == operation:
                        raise self.native.BackendError("Fixture failure")
                    return original(name, data, timeout)

                backend.call = broken_call
                result = run_agent(QUESTION, backend)
                self.assert_abstain(result, "backend_error")


if __name__ == "__main__":
    unittest.main(verbosity=2)
