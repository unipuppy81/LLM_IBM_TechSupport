"""LangChain 문서 읽기 도구를 구현한다.

기존 V1의 검색 결과에서 지정된 문서 범위를 읽고, 요청별 근거 저장소에
등록한다. 검색 미리보기와 실제 근거를 구분하며, 문서 범위와 근거 길이
제한을 검증한다. 단위 테스트와 실제 검색 결과를 이용한 테스트를 제공한다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from .agent_model import ROOT, load_native_controller
from .agent_search import create_search_tool


class ReadArguments(BaseModel):
    """기존 V1의 문서 읽기 인자 형식을 정의한다."""

    model_config = ConfigDict(extra="forbid", strict=True)

    chunk_id: str = Field(min_length=1, max_length=200)
    offset: int = Field(ge=0, le=10_000_000)
    max_chars: int = Field(ge=1, le=6000)


def create_read_tool(
    found: dict[str, dict],
    evidence: dict[str, dict],
    max_evidence_chars: int = 16000,
):
    """요청별 검색 결과와 근거 저장소를 사용하는 읽기 도구를 생성한다."""
    native = load_native_controller()
    if type(max_evidence_chars) is not int or max_evidence_chars <= 0:
        raise ValueError("max_evidence_chars must be a positive integer")

    @tool(
        "read_document",
        args_schema=ReadArguments,
        description="Read a chunk returned by search. Use next_offset to read more.",
    )
    def read_document(chunk_id: str, offset: int, max_chars: int) -> str:
        """검색된 문서의 지정 범위를 읽고 근거 ID를 부여한다."""
        action = native.validate_action({
            "type": "tool_call",
            "name": "read_document",
            "arguments": {
                "chunk_id": chunk_id,
                "offset": offset,
                "max_chars": max_chars,
            },
        })
        args = action["arguments"]
        chunk_id = args["chunk_id"]
        offset = args["offset"]
        max_chars = args["max_chars"]

        # 검색에 성공한 문서만 읽을 수 있다.
        if chunk_id not in found:
            raise ValueError("chunk_id must come from a successful search")
        doc = found[chunk_id]
        text = doc["text"]
        if offset >= len(text):
            raise ValueError("offset is outside the chunk")

        body = text[offset:offset + max_chars]
        used_chars = sum(len(item["text"]) for item in evidence.values())
        if used_chars + len(body) > max_evidence_chars:
            raise ValueError("Evidence character budget exceeded. Finish using evidence already read.")

        # 모든 검증에 성공한 경우에만 근거를 등록한다.
        evidence_id = f"e{len(evidence) + 1}"
        if evidence_id in evidence:
            raise ValueError("Evidence ID already exists")
        end = offset + len(body)
        item = {
            "chunk_id": chunk_id,
            "filename": doc["filename"],
            "text": body,
            "start": offset,
            "end": end,
        }
        observation = {
            "ok": True,
            "evidence_id": evidence_id,
            **item,
            "next_offset": end if end < len(text) else None,
        }
        result = json.dumps(observation, ensure_ascii=False)
        evidence[evidence_id] = item
        return result

    return read_document


def self_test() -> None:
    """정상 읽기, 범위 제한, 근거 예산 및 요청 격리를 검사한다."""
    from unittest.mock import Mock

    text = "0123456789"
    found = {}
    evidence = {}
    backend = Mock(return_value=[{
        "chunk_id": "c1", "filename": "test.txt", "text": text,
    }])
    search = create_search_tool(backend, found)
    read = create_read_tool(found, evidence, max_evidence_chars=10)
    args = {"chunk_id": "c1", "offset": 0, "max_chars": 4}

    def expect_invalid(invalid):
        before = dict(evidence)
        try:
            read.invoke(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid read accepted")
        assert evidence == before

    # 검색 전에는 문서 읽기가 불가능하다.
    expect_invalid(args)
    search.invoke({"query": "test", "strategy": "hybrid", "top_k": 1})
    assert not evidence

    first = json.loads(read.invoke(args))
    assert first == {
        "ok": True, "evidence_id": "e1", "chunk_id": "c1",
        "filename": "test.txt", "text": "0123", "start": 0,
        "end": 4, "next_offset": 4,
    }
    assert evidence["e1"]["text"] == "0123"

    for invalid in (
        {**args, "chunk_id": "missing"},
        {**args, "offset": -1},
        {**args, "offset": True},
        {**args, "offset": 10},
        {**args, "max_chars": 0},
        {**args, "max_chars": 6001},
        {**args, "extra": "unexpected"},
        {**args, "max_chars": 7},
    ):
        expect_invalid(invalid)

    second = json.loads(read.invoke({**args, "offset": first["next_offset"], "max_chars": 6000}))
    assert second["evidence_id"] == "e2"
    assert second["text"] == "456789"
    assert second["end"] == len(text)
    assert second["next_offset"] is None
    assert sum(len(item["text"]) for item in evidence.values()) == 10
    expect_invalid(args)
    assert backend.call_count == 1

    # 다른 요청에는 이전 요청의 문서나 근거를 공유하지 않는다.
    other_found = {}
    other_evidence = {}
    other_read = create_read_tool(other_found, other_evidence)
    try:
        other_read.invoke(args)
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-request document access accepted")
    assert not other_evidence and len(evidence) == 2
    print("LangChain Read Document Tool Self Test: OK")


def main() -> None:
    """자체 테스트 또는 실제 검색 결과에 대한 읽기 테스트를 실행한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    options = parser.parse_args()
    if options.self_test:
        self_test()
        return

    native = load_native_controller()
    limits = native.Limits()
    question = native.text_arg(options.question, "question", 6000)
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        found = {}
        evidence = {}
        search = create_search_tool(
            lambda operation, data: worker.call(operation, data, limits.call_timeout),
            found,
        )
        read = create_read_tool(found, evidence, limits.max_evidence_chars)
        observation = json.loads(search.invoke({
            "query": question, "strategy": "hybrid", "top_k": 1,
        }))
        if not observation["results"]:
            raise SystemExit("Search returned no documents; read test not completed.")

        # 이번 단계는 읽기 도구만 검증하므로 테스트 코드가 문서를 선택한다.
        chunk_id = observation["results"][0]["chunk_id"]
        result = json.loads(read.invoke({
            "chunk_id": chunk_id, "offset": 0, "max_chars": 1000,
        }))
        assert result["text"] == found[chunk_id]["text"][:1000]
        assert evidence[result["evidence_id"]]["text"] == result["text"]
        print(json.dumps({
            "observation": result,
            "cached_documents": len(found),
            "evidence_count": len(evidence),
            "evidence_chars": sum(len(item["text"]) for item in evidence.values()),
            "tool_executed": True,
        }, ensure_ascii=False, indent=2))
        print("LangChain Read Document Tool Integration Test: OK")
    finally:
        worker.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
