"""MCP 검색 결과와 읽은 근거를 단일 STDIO 서버 프로세스에 보관한다.

한 Client 연결을 한 요청에 사용한다. 여러 질문에 연결을 재사용하는
경우에는 별도의 요청별 상태 격리 정책이 필요하다.
"""
from __future__ import annotations

from threading import Lock
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

if __package__:
    from .mcp_search import SearchBackend, search_documents
else:
    from mcp_search import SearchBackend, search_documents


class ReadResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ok: Literal[True]
    evidence_id: str
    chunk_id: str
    filename: str
    text: Annotated[str, Field(min_length=1, max_length=6000)]
    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=1)]
    next_offset: Annotated[int, Field(ge=1)] | None


class DocumentState:
    """성공한 검색의 문서만 저장하고 읽기 성공 시 근거를 발급한다."""

    def __init__(self, backend=None, max_evidence_chars=16000):
        if type(max_evidence_chars) is not int or max_evidence_chars <= 0:
            raise ValueError("Invalid evidence budget")
        self.backend = SearchBackend() if backend is None else backend
        self.found = {}
        self.evidence = {}
        self.max_evidence_chars = max_evidence_chars
        self.lock = Lock()

    def search(self, query, strategy, top_k):
        with self.lock:
            return search_documents(self.backend, query, strategy, top_k, found=self.found)

    def read(self, chunk_id, offset, max_chars):
        if not isinstance(chunk_id, str) or not chunk_id.strip() or len(chunk_id) > 200:
            raise ValueError("Invalid chunk_id")
        if type(offset) is not int or not 0 <= offset <= 10_000_000:
            raise ValueError("Invalid offset")
        if type(max_chars) is not int or not 1 <= max_chars <= 6000:
            raise ValueError("Invalid max_chars")
        with self.lock:
            if chunk_id not in self.found:
                raise ValueError("chunk_id must come from a successful search")
            doc = self.found[chunk_id]
            text = doc["text"]
            if offset >= len(text):
                raise ValueError("offset is outside the chunk")
            body = text[offset:offset + max_chars]
            used = sum(len(item["text"]) for item in self.evidence.values())
            if used + len(body) > self.max_evidence_chars:
                raise ValueError("Evidence character budget exceeded")
            end = offset + len(body)
            evidence_id = f"e{len(self.evidence) + 1}"
            item = {"chunk_id": chunk_id, "filename": doc["filename"],
                    "text": body, "start": offset, "end": end}
            response = ReadResponse.model_validate({
                "ok": True, "evidence_id": evidence_id, **item,
                "next_offset": end if end < len(text) else None,
            })
            self.evidence[evidence_id] = item
            return response


def register_read_tool(server, state: DocumentState):
    @server.tool(structured_output=True)
    def read_document(
        chunk_id: Annotated[str, Field(min_length=1, max_length=200)],
        offset: Annotated[int, Field(strict=True, ge=0, le=10_000_000)],
        max_chars: Annotated[int, Field(strict=True, ge=1, le=6000)],
    ) -> ReadResponse:
        """Read a previously searched chunk. Use next_offset to continue reading."""
        return state.read(chunk_id, offset, max_chars)


def self_test():
    from unittest.mock import Mock

    doc = {"chunk_id": "c1", "filename": "test.txt", "text": "0123456789"}
    backend = Mock(return_value=[doc])
    state = DocumentState(backend, max_evidence_chars=10)

    def reject(fn, *args):
        before = (dict(state.found), dict(state.evidence))
        try:
            fn(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid operation accepted")
        assert before == (state.found, state.evidence)

    reject(state.read, "c1", 0, 4)
    state.search("q", "hybrid", 1)
    assert not state.evidence
    first = state.read("c1", 0, 4)
    assert first.model_dump() == {"ok": True, "evidence_id": "e1", "chunk_id": "c1",
        "filename": "test.txt", "text": "0123", "start": 0, "end": 4, "next_offset": 4}
    second = state.read("c1", first.next_offset, 6000)
    assert second.text == "456789" and second.next_offset is None and second.evidence_id == "e2"
    print("Search / Read / Continuation: PASS")
    for args in [("missing", 0, 1), ("c1", -1, 1), ("c1", True, 1),
                 ("c1", 10, 1), ("c1", 0, 0), ("c1", 0, 6001), ("c1", 0, 1)]:
        reject(state.read, *args)
    print("Read Arguments / Evidence Budget: PASS")
    other = DocumentState(backend)
    reject(other.read, "c1", 0, 1)
    assert not other.found and not other.evidence
    backend.return_value = [{"chunk_id": "c2", "filename": "test.txt", "text": "abc"}, None]
    reject(state.search, "q", "hybrid", 2)
    assert "c2" not in state.found
    backend.return_value = [{**doc, "text": "changed"}]
    reject(state.search, "q", "hybrid", 1)
    print("Session Isolation / Atomic Search Cache: PASS")
    print("MCP Read Document Tool Self Test: OK")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.parse_args()
    self_test()
