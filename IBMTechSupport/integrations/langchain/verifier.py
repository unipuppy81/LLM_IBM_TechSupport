"""기존 V2의 Grounding Verification을 LangChain에 연결한다."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from langchain_core.runnables import RunnableLambda

from .model import load_runtime


def verify_answer(
    data: dict,
    verify_fn: Callable | None = None,
) -> dict:
    runtime = load_runtime()
    if verify_fn is None:
        verify_fn = runtime.verify

    question = data["question"]
    documents = data["documents"]
    candidate = data["candidate"]

    result = {
        "answer": runtime.ABSTAIN,
        "grounding": None,
        "applicability_yes": None,
    }

    # 근거가 없으면 생성 및 검증을 수행하지 않는 기존 V2 규칙을 유지한다.
    if not documents:
        return result

    if not isinstance(candidate, str):
        raise TypeError("Invalid generated answer")

    # 생성 모델이 답변을 거부하면 추가 검증을 수행하지 않는다.
    if not candidate.strip() or candidate == runtime.ABSTAIN:
        return result

    grounding, applicability_yes = verify_fn(question, documents, candidate)
    result["grounding"] = grounding
    result["applicability_yes"] = applicability_yes

    # 기존 임계값과 AND 판정 조건을 그대로 사용한다.
    if runtime.accepted(grounding, applicability_yes):
        result["answer"] = candidate

    return result


verifier_runnable = RunnableLambda(verify_answer)


def self_test() -> None:
    from unittest.mock import Mock, patch

    runtime = load_runtime()
    question = "Does StoredIQ support TLS 1.2?"
    documents = [{
        "chunk_id": "a",
        "filename": "a.txt",
        "text": "StoredIQ supports TLS 1.2.",
        "start": 0,
        "end": len("StoredIQ supports TLS 1.2."),
    }]
    candidate = "StoredIQ supports TLS 1.2."
    data = {"question": question, "documents": documents, "candidate": candidate}
    scores = (runtime.NLI_THRESHOLD, runtime.APP_THRESHOLD)
    mock_verify = Mock(return_value=scores)

    with patch.object(runtime, "verify", mock_verify):
        # 임계값과 동일한 점수도 통과한다.
        result = verifier_runnable.invoke(data)
        assert result == {
            "answer": candidate,
            "grounding": scores[0],
            "applicability_yes": scores[1],
        }
        mock_verify.assert_called_once_with(question, documents, candidate)

        # 하나의 점수라도 임계값 미만이면 답변을 거부한다.
        for pair in ((scores[0] / 2, 1.0), (1.0, scores[1] / 2)):
            mock_verify.return_value = pair
            result = verifier_runnable.invoke(data)
            assert result["answer"] == runtime.ABSTAIN
            assert result["grounding"] == pair[0]
            assert result["applicability_yes"] == pair[1]

        # 근거 부족 및 생성 단계의 거부는 검증을 건너뛴다.
        mock_verify.reset_mock()
        for item in (
            {**data, "documents": []},
            {**data, "candidate": ""},
            {**data, "candidate": "   "},
            {**data, "candidate": runtime.ABSTAIN},
        ):
            assert verifier_runnable.invoke(item) == {
                "answer": runtime.ABSTAIN,
                "grounding": None,
                "applicability_yes": None,
            }
        mock_verify.assert_not_called()

        # 비정상 후보 답변과 검증 점수는 오류로 처리한다.
        for item, pair, error_type in (
            ({**data, "candidate": None}, scores, TypeError),
            (data, (float("nan"), 1.0), ValueError),
            (data, (1.0, 1.1), ValueError),
        ):
            mock_verify.return_value = pair
            try:
                verifier_runnable.invoke(item)
            except error_type:
                pass
            else:
                raise AssertionError("Invalid verifier input was not rejected")

        # GPU 오류를 정상적인 답변 거부로 변환하지 않는다.
        mock_verify.side_effect = RuntimeError("GPU failure")
        try:
            verifier_runnable.invoke(data)
        except RuntimeError as exc:
            assert str(exc) == "GPU failure"
        else:
            raise AssertionError("Verification error was not propagated")

    print("LangChain Verifier Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.question.strip() or len(args.question) > 6000:
        parser.error("Expected a nonempty question of at most 6000 characters")

    from .context import context_runnable
    from .model import model_runnable
    from .prompt import prompt_runnable
    from .retriever import IBMTechSupportRetriever

    runtime = load_runtime()
    question = args.question.strip()
    documents = (IBMTechSupportRetriever() | context_runnable).invoke(question)

    candidate = runtime.ABSTAIN
    seconds = 0.0
    tokens = 0
    if documents:
        candidate, seconds, tokens = (prompt_runnable | model_runnable).invoke({
            "question": question,
            "documents": documents,
        })

    result = verifier_runnable.invoke({
        "question": question,
        "documents": documents,
        "candidate": candidate,
    })
    print(json.dumps({
        **result,
        "reason": "answered" if result["answer"] != runtime.ABSTAIN else "model_refused",
        "generation_seconds": seconds,
        "input_tokens": tokens,
        "selected_chunks": len(documents),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
