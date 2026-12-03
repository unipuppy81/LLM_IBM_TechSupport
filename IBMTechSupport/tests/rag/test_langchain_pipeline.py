"""Native V2와 LangChain RAG의 동작 일관성을 검증한다."""

import unittest
from unittest.mock import Mock

from langchain_core.runnables import RunnableLambda

from IBMTechSupport.integrations.langchain.model import load_runtime
from IBMTechSupport.integrations.langchain.pipeline import create_pipeline
from IBMTechSupport.integrations.langchain.retriever import IBMTechSupportRetriever
from IBMTechSupport.integrations.langchain.verifier import verify_answer


class TestLangChainPipeline(unittest.TestCase):
    def setUp(self):
        self.runtime = load_runtime()
        self.question = "Does StoredIQ support TLS 1.2?"
        self.answer = "StoredIQ 7.6.0.5 and above support TLS 1.2."
        self.rows = [
            {"chunk_id": str(i), "filename": f"{i}.txt", "text": f"Evidence {i}."}
            for i in range(4)
        ]
        self.scores = (self.runtime.NLI_THRESHOLD, self.runtime.APP_THRESHOLD)
        self.generation = (self.answer, 1.0, 100)

    def make_backends(self, rows=None, generation=None, scores=None):
        rows = self.rows if rows is None else rows
        generation = self.generation if generation is None else generation
        scores = self.scores if scores is None else scores
        self.native = Mock()
        self.langchain = Mock()

        for backend in (self.native, self.langchain):
            backend.retrieve.return_value = rows
            backend.generate.return_value = generation
            backend.verify.return_value = scores

        self.chain = create_pipeline(
            retriever=IBMTechSupportRetriever(retrieve_fn=self.langchain.retrieve),
            generator=RunnableLambda(self.langchain.generate),
            verifier=RunnableLambda(self.verify_langchain),
        )

    def verify_langchain(self, data):
        return verify_answer(data, verify_fn=self.langchain.verify)

    def run_native(self, question):
        return self.runtime.run_qlora_rag(
            question,
            retrieve_fn=self.native.retrieve,
            generate_fn=self.native.generate,
            verify_fn=self.native.verify,
        )

    def compare(self, question=None):
        question = self.question if question is None else question
        native = self.run_native(question)
        langchain = self.chain.invoke(question)

        # 전체 실행 시간만 실제 호출마다 달라질 수 있다.
        self.assertGreaterEqual(native["stats"]["seconds"], 0)
        self.assertGreaterEqual(langchain["stats"]["seconds"], 0)
        native["stats"].pop("seconds")
        langchain["stats"].pop("seconds")
        self.assertEqual(native, langchain)

        # 실제 검색 및 검증 입력까지 동일한지 확인한다.
        self.assertEqual(self.native.retrieve.call_args_list, self.langchain.retrieve.call_args_list)
        self.assertEqual(self.native.verify.call_args_list, self.langchain.verify.call_args_list)
        if self.native.generate.called:
            from inference_core import build_rag_prompt

            query, docs = self.native.generate.call_args.args
            messages = build_rag_prompt(query, docs, self.runtime.CONFIG["prompt"])
            self.langchain.generate.assert_called_once_with(messages)
        else:
            self.langchain.generate.assert_not_called()
        return langchain

    def assert_refused(self, result):
        self.assertEqual(result["answer"], self.runtime.ABSTAIN)
        self.assertEqual(result["reason"], "model_refused")
        self.assertEqual(result["sources"], [])
        self.assertTrue(result["normal_termination"])

    def test_accepted_at_threshold(self):
        self.make_backends()
        result = self.compare()
        self.assertEqual(result["answer"], self.answer)
        self.assertEqual(result["reason"], "answered")
        self.assertEqual(result["version"], self.runtime.VERSION)
        self.assertEqual(result["stats"]["selected_chunks"], 3)
        self.assertEqual(result["stats"]["input_tokens"], 100)
        self.assertEqual(result["sources"], [
            {"chunk_id": str(i), "filename": f"{i}.txt"} for i in range(3)
        ])
        for backend in (self.native, self.langchain):
            self.assertEqual([call[0] for call in backend.mock_calls], [
                "retrieve", "generate", "verify"
            ])

    def test_grounding_below_threshold(self):
        self.make_backends(scores=(self.scores[0] / 2, 1.0))
        self.assert_refused(self.compare())

    def test_applicability_below_threshold(self):
        self.make_backends(scores=(1.0, self.scores[1] / 2))
        self.assert_refused(self.compare())

    def test_no_evidence(self):
        self.make_backends(rows=[])
        result = self.compare()
        self.assert_refused(result)
        self.assertEqual(result["stats"]["selected_chunks"], 0)
        self.assertEqual(result["stats"]["input_tokens"], 0)
        self.assertEqual(result["stats"]["generation_seconds"], 0.0)
        for backend in (self.native, self.langchain):
            backend.generate.assert_not_called()
            backend.verify.assert_not_called()

    def test_only_first_three_and_duplicates(self):
        self.make_backends(rows=[self.rows[0], self.rows[0], {
            **self.rows[2], "text": " "
        }, self.rows[3]])
        result = self.compare()
        self.assertEqual(result["stats"]["selected_chunks"], 1)
        self.assertEqual(result["sources"], [{"chunk_id": "0", "filename": "0.txt"}])

    def test_context_budget(self):
        self.make_backends(rows=[{**self.rows[0], "text": "x" * 12000}, self.rows[1]])
        result = self.compare()
        self.assertEqual(result["stats"]["selected_chunks"], 1)

    def test_generator_refusal(self):
        self.make_backends(generation=(self.runtime.ABSTAIN, 1.0, 100))
        self.assert_refused(self.compare())
        self.native.verify.assert_not_called()
        self.langchain.verify.assert_not_called()

    def test_blank_candidate(self):
        for candidate in ("", "   "):
            with self.subTest(candidate=candidate):
                self.make_backends(generation=(candidate, 1.0, 100))
                self.assert_refused(self.compare())
                self.native.verify.assert_not_called()
                self.langchain.verify.assert_not_called()

    def test_question_normalization(self):
        self.make_backends()
        self.compare("  " + self.question + "  ")
        self.langchain.retrieve.assert_called_once_with(self.question)

    def test_invalid_question(self):
        for question in (None, 42, "", "   ", "x" * 6001):
            with self.subTest(question=question):
                self.make_backends()
                with self.assertRaises(ValueError):
                    self.run_native(question)
                with self.assertRaises(ValueError):
                    self.chain.invoke(question)
                self.native.retrieve.assert_not_called()
                self.langchain.retrieve.assert_not_called()

    def test_invalid_candidate(self):
        self.make_backends(generation=(None, 1.0, 100))
        for run in (self.run_native, self.chain.invoke):
            with self.assertRaisesRegex(TypeError, "Invalid generated answer"):
                run(self.question)
        self.native.verify.assert_not_called()
        self.langchain.verify.assert_not_called()

    def test_invalid_verifier_scores(self):
        for scores in ((float("nan"), 1.0), (1.0, float("inf")), (-0.1, 1.0), (1.0, 1.1)):
            with self.subTest(scores=scores):
                self.make_backends(scores=scores)
                for run in (self.run_native, self.chain.invoke):
                    with self.assertRaisesRegex(ValueError, "Invalid verifier score"):
                        run(self.question)

    def test_backend_failure(self):
        stages = ("retrieve", "generate", "verify")
        for index, stage in enumerate(stages):
            with self.subTest(stage=stage):
                self.make_backends()
                for backend in (self.native, self.langchain):
                    getattr(backend, stage).side_effect = RuntimeError("GPU failure")
                for run in (self.run_native, self.chain.invoke):
                    with self.assertRaisesRegex(RuntimeError, "GPU failure"):
                        run(self.question)
                for backend in (self.native, self.langchain):
                    self.assertEqual([call[0] for call in backend.mock_calls], list(stages[:index + 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
