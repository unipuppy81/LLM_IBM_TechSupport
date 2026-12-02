"""Offline unit tests; no GPU or Hugging Face weights needed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import rag_guardrails_relaxed as relaxed


class RelaxedJudgeTest(unittest.TestCase):
    def test_documents_missing(self):
        self.assertEqual(relaxed.judge_evidence_relaxed(None, None, "question", [])["decision"], "NO")

    def test_same_input_template_and_model_call(self):
        docs = [{"filename": "a.txt", "text": "IBM solution: change setting X."}]
        with patch.object(relaxed, "_llm_decision", return_value={"decision": "YES", "raw": "YES", "seconds": 0.1}) as spy:
            result = relaxed.judge_evidence_relaxed(None, None, "How to fix?", docs)
        self.assertEqual(result["decision"], "YES")
        args = spy.call_args.args
        self.assertEqual(args[2], relaxed.RELAXED_ANSWERABILITY_SYSTEM)
        self.assertIn("How to fix?", args[3])
        self.assertIn("IBM solution: change setting X.", args[3])
        self.assertNotIn("is_impossible", args[3])

    def test_relaxed_runner_keeps_verifier(self):
        with patch.object(relaxed, "judge_evidence_relaxed", return_value={"decision": "YES", "raw": "YES", "seconds": 0.1}):
            result = relaxed.answer_with_relaxed_guardrails(
                question="How?", retrieved_documents=[{"filename": "doc.txt", "text": "solution"}],
                model=None, tokenizer=None, generation_config=None, prompt_config={},
                generate_answer=lambda *args: ("Do X.", 1.0, 100),
                top_k=1, retry_top_k=1,
                verify_fn=lambda *args: {"decision": "NO", "raw": "NO", "seconds": 0.1},
            )
        self.assertEqual(result["status"], "ANSWER_NO")
        self.assertEqual(result["answer"], relaxed.ABSTAIN)

    def test_prompt_does_not_allow_keyword_only_match(self):
        self.assertIn("Keyword similarity alone", relaxed.RELAXED_ANSWERABILITY_SYSTEM)
        self.assertIn("Do not invent facts", relaxed.RELAXED_ANSWERABILITY_SYSTEM)




if __name__ == "__main__":
    unittest.main()
