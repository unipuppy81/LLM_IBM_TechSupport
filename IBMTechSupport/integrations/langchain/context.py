"""LangChain 검색 결과를 기존 V2의 Context 형식으로 변환한다."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


def select_context(documents: list[Document]) -> list[dict]:
    # 기존 모듈을 가져오기 전에 scripts 경로를 등록한다.
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))

    from IBMTechSupport.scripts.agent.qlora_rag_runtime import select_documents

    # LangChain Document를 기존 V2의 검색 결과 형식으로 변환한다.
    rows = [
        {
            "chunk_id": doc.metadata["chunk_id"],
            "filename": doc.metadata["filename"],
            "text": doc.page_content,
        }
        for doc in documents
    ]

    # 기존 V2의 청크 선택 규칙을 그대로 사용한다.
    return select_documents(rows)


context_runnable = RunnableLambda(select_context)


def self_test() -> None:
    def make_document(chunk_id: str, text: str) -> Document:
        return Document(
            page_content=text,
            metadata={"chunk_id": chunk_id, "filename": f"{chunk_id}.txt"},
        )

    # 상위 3개 검사, 중복 및 빈 청크 제외, 원본 보존을 검증한다.
    first = make_document("a", "Original evidence.\n")
    documents = [first, first, make_document("b", " "), make_document("c", "Fourth")]
    result = context_runnable.invoke(documents)
    assert result == [
        {
            "chunk_id": "a",
            "filename": "a.txt",
            "text": first.page_content,
            "start": 0,
            "end": len(first.page_content),
        }
    ]

    # 최대 12,000자 제한을 검증한다.
    documents = [make_document("a", "x" * 12000), make_document("b", "y")]
    result = context_runnable.invoke(documents)
    assert len(result) == 1
    assert len(result[0]["text"]) == 12000

    # 정상적인 상위 3개 선택과 빈 검색 결과를 검증한다.
    documents = [make_document(str(i), "Evidence") for i in range(4)]
    result = context_runnable.invoke(documents)
    assert [doc["chunk_id"] for doc in result] == ["0", "1", "2"]
    assert context_runnable.invoke([]) == []

    print("LangChain Context Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()


if __name__ == "__main__":
    main()
