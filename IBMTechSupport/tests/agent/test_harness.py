"""Exercise the tool flow without GPUs, models, or retrieval assets."""

import unittest
from unittest.mock import Mock, patch

from agent.harness import ABSTAIN, APP_THRESHOLD, NLI_THRESHOLD, SupportAgent, Verification
from agent.runtime import guarded_rewrite
from evaluate.evaluate_agent import replay_first_attempt


def document(chunk_id, text="Technical support text."):
    return {"chunk_id": chunk_id, "filename": f"{chunk_id}.txt", "text": text}


class SupportAgentTests(unittest.TestCase):
    def setUp(self):
        self.question = "What is the cause of error ABC1234?"
        self.search = Mock(return_value=[document("primary")])
        self.rewrite = Mock(return_value=self.question)
        self.generate = Mock(return_value="The configured service is stopped.")
        self.verify = Mock(return_value=Verification(NLI_THRESHOLD, 0.6, 0.2, 0.2))
        self.agent = SupportAgent(
            search=self.search, rewrite=self.rewrite, generate=self.generate, verify=self.verify,
        )

    def test_first_attempt_uses_c1_top3_and_short_circuits(self):
        self.search.return_value = [
            document("one"), document("one"), document("three", "x" * 12001), document("four"),
        ]
        baseline, agent = self.agent.compare(self.question)
        self.assertEqual(agent.answer, baseline.answer)
        self.assertEqual(agent.as_dict()["sources"], [{"chunk_id": "one", "filename": "one.txt"}])
        self.search.assert_called_once_with(self.question, "stage3", 10)
        self.verify.assert_called_once()
        self.rewrite.assert_not_called()

    def test_static_baseline_accepts_scores_at_c1_thresholds_without_retry(self):
        self.verify.return_value = Verification(NLI_THRESHOLD, APP_THRESHOLD, 0.5, 0.1)
        self.assertNotEqual(self.agent.answer(self.question, agent=False).answer, ABSTAIN)
        self.rewrite.assert_not_called()

    def test_applicability_veto_rewrites_and_verifies_using_original_question(self):
        self.rewrite.return_value = "Cause of ABC1234?"
        self.search.side_effect = [[document("primary")], [document("retry")]]
        self.verify.side_effect = [
            Verification(NLI_THRESHOLD, 0.3, 0.6, 0.1),
            Verification(NLI_THRESHOLD, 0.6, 0.3, 0.1),
        ]
        baseline, agent = self.agent.compare(self.question)
        self.assertEqual(baseline.reason, "accepted")
        self.assertEqual(agent.attempts[0].decision(agent=True), "applicability_not_yes")
        self.assertEqual(agent.as_dict()["sources"][0]["chunk_id"], "retry")
        self.search.assert_called_with("Cause of ABC1234?", "stage3", 10)
        self.assertTrue(all(call.args[0] == self.question for call in self.generate.call_args_list))
        self.assertTrue(all(call.args[0] == self.question for call in self.verify.call_args_list))

    def test_empty_search_falls_back_to_hybrid_once(self):
        self.search.side_effect = [[], [document("retry")]]
        self.verify.return_value = Verification(0, 0.8, 0.1, 0.1)
        result = self.agent.answer(self.question)
        self.search.assert_called_with(self.question, "hybrid", 10)
        self.assertEqual(result.answer, ABSTAIN)
        self.assertEqual(result.reason, "c1_verifier_rejected")
        self.assertEqual(self.search.call_count, 2)
        self.generate.assert_called_once()
        self.verify.assert_called_once()

    def test_identical_context_skips_second_generation(self):
        self.generate.return_value = ABSTAIN
        result = self.agent.answer(self.question)
        trace = result.as_dict()
        self.assertEqual(trace["retry_skipped"], "identical_context")
        self.assertIsNone(trace["attempts"][1]["agent_decision"])
        self.assertEqual(trace["reason"], "generator_refused")
        self.assertEqual(trace["sources"], [])
        self.generate.assert_called_once()
        self.verify.assert_not_called()

    def test_mixed_refusal_and_invalid_scores_are_never_returned(self):
        self.search.side_effect = [[document("primary")], [document("retry")]]
        self.generate.side_effect = [f"{ABSTAIN}. Extra answer.", "Extra answer."]
        self.verify.return_value = Verification(float("nan"), 0.8, 0.1, 0.1)
        result = self.agent.answer(self.question).as_dict()
        self.assertEqual(result["answer"], ABSTAIN)
        self.assertIsNone(result["attempts"][1]["verification"]["grounding"])
        self.verify.assert_called_once()

    def test_guarded_rewrite_preserves_detected_technical_signals(self):
        question = "How do I fix ORA-1234 in Db2 version 11.5?"
        with patch("constraint_retrieval.rewrite_query", return_value="How do I fix ORA-4321?"):
            self.assertEqual(guarded_rewrite(question), question)
        shorter = "Resolve ORA-1234 in Db2 version 11.5"
        with patch("constraint_retrieval.rewrite_query", return_value=shorter):
            self.assertEqual(guarded_rewrite(question), shorter)

    def test_historical_c1_replay_reproduces_all_reference_counts(self):
        results = replay_first_attempt()
        c1 = results["arms"]["c1"]
        self.assertEqual((c1["technical_correct"], c1["false_refusal"], c1["impossible_response"]), (46, 5, 29))
        self.assertEqual(c1["token_f1_pct"], 29.31)
        self.assertEqual(results["would_trigger_retry"], 19)


if __name__ == "__main__":
    unittest.main()
