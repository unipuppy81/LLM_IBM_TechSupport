from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field


def native_retrieve(question: str) -> list[dict]:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"

    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from IBMTechSupport.scripts.agent.qlora_rag_runtime import retrieve

    return retrieve(question)


class IBMTechSupportRetriever(BaseRetriever):
    # 테스트에서는 실제 GPU 검색 대신 Mock 함수를 주입할 수 있다.
    retrieve_fn: Callable[[str], list[dict]] = Field(default=native_retrieve, exclude=True, repr=False)

    def _get_relevant_documents(self, query: str) -> list[Document]:
        # 기존 BM25 + Dense + RRF + CrossEncoder 검색을 실행한다.
        results = self.retrieve_fn(query)

        # 기존 검색 순위, 원본 텍스트, 청크 ID 및 파일명을 보존한다.
        return [
            Document(
                page_content=doc["text"],
                metadata={"chunk_id": doc["chunk_id"], "filename": doc["filename"]}
                )
            for doc in results
        ]


def self_test() -> None:
    from unittest.mock import Mock

    question = "Does StoredIQ support TLS 1.2?"
    rows = [
        {"chunk_id": "a", "filename": "a.txt", "text": "First evidence.\n"},
        {"chunk_id": "b", "filename": "b.txt", "text": "Second evidence."},
    ]
    mock_retrieve = Mock(return_value=rows)
    retriever = IBMTechSupportRetriever(retrieve_fn=mock_retrieve)
    documents = retriever.invoke(question)

    mock_retrieve.assert_called_once_with(question)
    assert all(isinstance(doc, Document) for doc in documents)
    assert [doc.page_content for doc in documents] == [row["text"] for row in rows]
    assert [doc.metadata for doc in documents] == [
        {"chunk_id": row["chunk_id"], "filename": row["filename"]}
        for row in rows
    ]

    # 검색 결과가 없는 경우 빈 리스트를 반환한다.
    mock_retrieve.return_value = []
    assert retriever.invoke(question) == []

    # 인프라 오류는 근거 부족으로 처리하지 않고 그대로 전달한다.
    mock_retrieve.side_effect = RuntimeError("GPU failure")
    try:
        retriever.invoke(question)
    except RuntimeError as exc:
        assert str(exc) == "GPU failure"
    else:
        raise AssertionError("Retrieval error was not propagated")

    print("LangChain Retriever Self Test: OK")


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

    documents = IBMTechSupportRetriever().invoke(args.question.strip())
    print(json.dumps([
        {**doc.metadata, "text": doc.page_content}
        for doc in documents
    ], ensure_ascii=False, indent=2))
    print("Retrieved Documents:", len(documents))


if __name__ == "__main__":
    main()
