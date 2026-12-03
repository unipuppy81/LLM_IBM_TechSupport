"""기존 Hybrid / Stage3 검색 엔진을 MCP 검색 도구에서 재사용한다."""
from __future__ import annotations

from contextlib import redirect_stdout
from pathlib import Path
from threading import Lock
import sys
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
PREVIEW_CHARS = 450


class SearchPreview(BaseModel):
    """검색 결과 한 건의 명시적 MCP 출력 스키마."""

    model_config = ConfigDict(extra="forbid", strict=True)
    chunk_id: str
    filename: str
    preview: Annotated[str, Field(max_length=PREVIEW_CHARS)]
    characters: Annotated[int, Field(ge=0)]


class SearchResponse(BaseModel):
    """MCP Client와 공유하는 검색 응답 계약."""

    model_config = ConfigDict(extra="forbid", strict=True)
    ok: Literal[True]
    results: Annotated[list[SearchPreview], Field(max_length=10)]


class SearchBackend:
    """검색 모델과 인덱스를 필요할 때만 로드하고 서버 프로세스 내에서 재사용한다."""

    def __init__(self):
        self.search_system = None
        self.reranker = None
        self.lock = Lock()

    def __call__(self, query: str, strategy: str, top_k: int) -> list[dict]:
        # 기존 검색 코드의 출력은 STDIO 프로토콜과 분리한다.
        with self.lock, redirect_stdout(sys.stderr):
            if str(SCRIPTS_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPTS_DIR))

            from inference_core import load_search_system, retrieve_all
            from constraint_retrieval import get_chunk_text, retrieve_all_stage2

            if self.search_system is None:
                self.search_system = load_search_system()

            if strategy == "stage3":
                if self.reranker is None:
                    from huggingface_hub import snapshot_download
                    from sentence_transformers import CrossEncoder
                    from reranker_search import RERANKER_MODEL, MAX_LENGTH

                    path = snapshot_download(RERANKER_MODEL, local_files_only=True)
                    self.reranker = CrossEncoder(path, device="cuda", max_length=MAX_LENGTH)
                groups, _ = retrieve_all_stage2(
                    [query], top_k, search_system=self.search_system,
                    reranker=self.reranker, stage3_light=True,
                )
            else:
                groups, _ = retrieve_all([query], "hybrid", top_k, self.search_system)

            if len(groups) != 1:
                raise ValueError("Unexpected search result group count")

            documents = []
            chunks = self.search_system[3]
            for doc in groups[0]:
                row_id = doc["row_id"]
                if type(row_id) is not int or not 0 <= row_id < len(chunks):
                    # FAISS/NumPy 결과의 정수 스칼라도 허용한다.
                    from numbers import Integral
                    if isinstance(row_id, bool) or not isinstance(row_id, Integral) or not 0 <= row_id < len(chunks):
                        raise ValueError("Invalid corpus row ID")
                chunk = chunks[row_id]
                if chunk.get("chunk_id") != doc["chunk_id"]:
                    raise ValueError("Corpus ID mismatch")
                documents.append({
                    "chunk_id": doc["chunk_id"],
                    "filename": doc["filename"],
                    "text": get_chunk_text(chunk),
                })
            return documents


def search_documents(backend, query: str, strategy: str, top_k: int, *, found=None) -> dict:
    """검색 인자를 검사하고 문서 미리보기만 반환한다. 검색은 근거 읽기가 아니다."""
    if not isinstance(query, str) or not query.strip() or len(query) > 6000:
        raise ValueError("query must be a nonempty string of at most 6000 characters")
    if strategy not in ("hybrid", "stage3"):
        raise ValueError("strategy must be hybrid or stage3")
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer from 1 to 10")

    documents = backend(query.strip(), strategy, top_k)
    if not isinstance(documents, list) or len(documents) > top_k:
        raise ValueError("Invalid search backend result")

    results = []
    seen = set()
    pending = {}
    for doc in documents:
        if not isinstance(doc, dict):
            raise ValueError("Invalid document")
        chunk_id = doc.get("chunk_id")
        filename = doc.get("filename")
        text = doc.get("text")
        if (not isinstance(chunk_id, str) or not chunk_id.strip()
                or not isinstance(filename, str) or not filename.strip()
                or not isinstance(text, str)):
            raise ValueError("Invalid search document fields")
        if chunk_id in seen:
            raise ValueError("Duplicate chunk ID")
        seen.add(chunk_id)
        pending[chunk_id] = {"chunk_id": chunk_id, "filename": filename, "text": text}
        results.append({
            "chunk_id": chunk_id,
            "filename": filename,
            "preview": text[:PREVIEW_CHARS],
            "characters": len(text),
        })
    response = SearchResponse.model_validate({"ok": True, "results": results}).model_dump()
    if found is not None:
        if len(set(found) | set(pending)) > 60:
            raise ValueError("Search document cache limit exceeded")
        for chunk_id, doc in pending.items():
            if chunk_id in found and found[chunk_id] != doc:
                raise ValueError("Conflicting document for previously searched chunk")
        found.update(pending)
    return response


def register_search_tool(server, backend=None, *, search_fn=None) -> None:
    """MCP Server에 검색 도구와 인자 스키마를 등록한다."""
    if search_fn is None:
        if backend is None:
            backend = SearchBackend()

        def search_fn(query, strategy, top_k):
            return search_documents(backend, query, strategy, top_k)

    @server.tool(structured_output=True)
    def search(
        query: Annotated[str, Field(min_length=1, max_length=6000)],
        strategy: Literal["hybrid", "stage3"],
        top_k: Annotated[int, Field(strict=True, ge=1, le=10)],
    ) -> SearchResponse:
        """Search IBM technical documents. Results are previews, not read evidence."""
        return SearchResponse.model_validate(search_fn(query, strategy, top_k))


def self_test() -> None:
    from unittest.mock import Mock

    text = "StoredIQ supports TLS 1.2. " * 30
    backend = Mock(return_value=[{"chunk_id": "c1", "filename": "test.txt", "text": text}])
    result = search_documents(backend, " StoredIQ TLS ", "hybrid", 1)
    backend.assert_called_once_with("StoredIQ TLS", "hybrid", 1)
    assert result == {"ok": True, "results": [{
        "chunk_id": "c1", "filename": "test.txt", "preview": text[:450],
        "characters": len(text),
    }]}
    assert SearchResponse.model_validate(result).model_dump() == result
    schema = SearchResponse.model_json_schema()
    assert set(schema["required"]) == {"ok", "results"}
    print("Search Preview / Backend Delegation: PASS")
    print("Search Output Schema: PASS")

    for args in [(" ", "hybrid", 1), ("q", "unknown", 1), ("q", "hybrid", 0),
                 ("q", "hybrid", 11), ("q", "hybrid", True)]:
        try:
            search_documents(backend, *args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid argument accepted")
    assert backend.call_count == 1
    print("Search Argument Validation: PASS")

    backend.return_value = []
    assert search_documents(backend, "q", "stage3", 1) == {"ok": True, "results": []}
    for rows in [[{"chunk_id": "c1"}], [None], [
        {"chunk_id": "c1", "filename": "a", "text": "a"},
        {"chunk_id": "c1", "filename": "a", "text": "a"},
    ]]:
        backend.return_value = rows
        try:
            search_documents(backend, "q", "hybrid", 2)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid result accepted")
    backend.side_effect = RuntimeError("backend error")
    try:
        search_documents(backend, "q", "hybrid", 1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Backend error swallowed")
    print("Empty / Malformed Results / Backend Failure: PASS")
    print("MCP Search Tool Self Test: OK")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
