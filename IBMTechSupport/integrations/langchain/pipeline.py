"""LCEL을 사용하여 기존 V2와 동일한 RAG 실행 경로를 구성한다."""

from __future__ import annotations

import argparse
import json
import time

from langchain_core.runnables import (
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)

from .context import context_runnable
from .model import load_runtime, model_runnable
from .prompt import prompt_runnable
from .retriever import IBMTechSupportRetriever
from .verifier import verifier_runnable


def prepare_request(question: str) -> dict:
    if not isinstance(question, str) or not question.strip() or len(question) > 6000:
        raise ValueError("Expected a nonempty question of at most 6000 characters")

    return {
        "question": question.strip(),
        "start": time.perf_counter(),
    }


def unpack_generation(data: dict) -> dict:
    candidate, seconds, tokens = data["generation"]
    return {
        **data,
        "candidate": candidate,
        "generation_seconds": seconds,
        "input_tokens": tokens,
    }


def finalize_response(data: dict) -> dict:
    runtime = load_runtime()
    verification = data["verification"]
    answer = verification["answer"]
    reason = "answered" if answer != runtime.ABSTAIN else "model_refused"
    documents = data["documents"]

    sources = []
    if reason == "answered":
        sources = [
            {"chunk_id": doc["chunk_id"], "filename": doc["filename"]}
            for doc in documents
        ]

    return {
        "version": runtime.VERSION,
        "answer": answer,
        "reason": reason,
        "normal_termination": True,
        "sources": sources,
        "stats": {
            "selected_chunks": len(documents),
            "input_tokens": data["input_tokens"],
            "generation_seconds": data["generation_seconds"],
            "grounding": verification["grounding"],
            "applicability_yes": verification["applicability_yes"],
            "seconds": time.perf_counter() - data["start"],
        },
    }


def create_pipeline(retriever=None, generator=None, verifier=None):
    """GPU 실행 단계는 순차적으로 연결하고 테스트용 모듈 주입을 지원한다."""
    runtime = load_runtime()

    if retriever is None:
        retriever = IBMTechSupportRetriever()
    if generator is None:
        generator = model_runnable
    if verifier is None:
        verifier = verifier_runnable

    retrieval_chain = (
        RunnableLambda(lambda data: data["question"])
        | retriever
        | context_runnable
    )

    # 근거가 없으면 프롬프트 구성과 모델 로딩을 건너뛴다.
    generation_chain = RunnableBranch(
        (lambda data: bool(data["documents"]), prompt_runnable | generator),
        RunnableLambda(lambda data: (runtime.ABSTAIN, 0.0, 0)),
    )

    # 근거가 없거나 모델이 거부하면 verifier 내부에서 실제 검증을 생략한다.
    # 각 assign을 분리하여 검색, 생성, 검증이 순차적으로 실행되도록 한다.
    return (
        RunnableLambda(prepare_request)
        | RunnablePassthrough.assign(documents=retrieval_chain)
        | RunnablePassthrough.assign(generation=generation_chain)
        | RunnableLambda(unpack_generation)
        | RunnablePassthrough.assign(verification=verifier)
        | RunnableLambda(finalize_response)
    )


def run_langchain_rag(question: str, *, config=None) -> dict:
    """기존 V2 응답 형식을 반환한다. 호출자는 GPU 요청을 직렬화해야 한다."""
    return create_pipeline().invoke(question, config=config)


def self_test() -> None:
    from unittest.mock import Mock

    from .verifier import verify_answer

    runtime = load_runtime()
    question = "Does StoredIQ support TLS 1.2?"
    text = "StoredIQ 7.6.0.5 and above support TLS 1.2."
    rows = [{"chunk_id": "a", "filename": "a.txt", "text": text}]
    scores = (runtime.NLI_THRESHOLD, runtime.APP_THRESHOLD)

    retrieve = Mock(return_value=rows)
    generate = Mock(return_value=(text, 1.0, 100))
    verify = Mock(return_value=scores)

    chain = create_pipeline(
        retriever=IBMTechSupportRetriever(retrieve_fn=retrieve),
        generator=RunnableLambda(generate),
        verifier=RunnableLambda(lambda data: verify_answer(data, verify_fn=verify)),
    )

    def compare_with_native() -> dict:
        expected = runtime.run_qlora_rag(
            question,
            retrieve_fn=retrieve,
            generate_fn=lambda question, documents: generate(
                prompt_runnable.invoke({"question": question, "documents": documents})
            ),
            verify_fn=verify,
        )
        result = chain.invoke(question)
        # 전체 실행 시간은 서로 다른 실행이므로 비교 대상에서 제외한다.
        for response in (expected, result):
            assert response["stats"]["seconds"] >= 0
        expected["stats"].pop("seconds")
        comparable = {**result, "stats": result["stats"].copy()}
        comparable["stats"].pop("seconds")
        assert expected == comparable
        return result

    assert compare_with_native()["answer"] == text
    verify.return_value = (runtime.NLI_THRESHOLD / 2, 1.0)
    assert compare_with_native()["answer"] == runtime.ABSTAIN

    retrieve.return_value = []
    generate.reset_mock()
    verify.reset_mock()
    assert compare_with_native()["reason"] == "model_refused"
    generate.assert_not_called()
    verify.assert_not_called()

    retrieve.return_value = rows
    generate.return_value = (runtime.ABSTAIN, 1.0, 100)
    assert compare_with_native()["answer"] == runtime.ABSTAIN
    verify.assert_not_called()

    retrieve.reset_mock()
    try:
        chain.invoke(" ")
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid question was not rejected")
    retrieve.assert_not_called()

    print("LangChain Pipeline Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    result = run_langchain_rag(args.question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
