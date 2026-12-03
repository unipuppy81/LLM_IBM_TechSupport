"""LangChain Search Tool using the existing V1 search backend."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Callable
from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent_model import (
    ROOT,
    QwenControllerChatModel,
    initial_request,
    load_native_controller,
)


class SearchArguments(BaseModel):
    """Strict argument schema matching the native V1 search operation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, max_length=6000)
    strategy: Literal["hybrid", "stage3"]
    top_k: int = Field(ge=1, le=10)


def create_search_tool(
    invoke_backend: Callable[[str, dict], list[dict]],
    found: dict[str, dict],
):
    """Build a search tool with a caller-owned, per-request document cache.

    Search returns previews, not evidence. Full documents remain in found
    for a later read_document call. Timeouts and backend failures propagate.
    """
    native = load_native_controller()

    @tool("search", args_schema=SearchArguments)
    def search(query: str, strategy: str, top_k: int) -> str:
        """Search IBM documents. Change query or strategy when necessary."""
        action = native.validate_action({
            "type": "tool_call",
            "name": "search",
            "arguments": {
                "query": query,
                "strategy": strategy,
                "top_k": top_k,
            },
        })
        args = action["arguments"]
        docs = invoke_backend("search", args)
        if not isinstance(docs, list) or len(docs) > args["top_k"]:
            raise ValueError("Invalid search backend result")

        # Validate the complete result before changing the request cache.
        pending = {}
        previews = []
        for doc in docs:
            if not isinstance(doc, dict):
                raise ValueError("Search result must be a document dictionary")
            chunk_id = doc.get("chunk_id")
            filename = doc.get("filename")
            body = doc.get("text")
            if (
                not isinstance(chunk_id, str) or not chunk_id.strip()
                or not isinstance(filename, str) or not filename.strip()
                or not isinstance(body, str)
            ):
                raise ValueError("Invalid search document fields")
            pending[chunk_id] = {
                "chunk_id": chunk_id,
                "filename": filename,
                "text": body,
            }
            previews.append({
                "chunk_id": chunk_id,
                "filename": filename,
                "preview": body[:450],
                "characters": len(body),
            })
        found.update(pending)
        return json.dumps({"ok": True, "results": previews}, ensure_ascii=False)

    return search


def self_test() -> None:
    from unittest.mock import Mock

    body = "StoredIQ supports TLS 1.2. " * 30
    backend = Mock(return_value=[{
        "chunk_id": "c1", "filename": "test.txt", "text": body,
    }])
    found = {}
    search = create_search_tool(backend, found)
    args = {"query": "StoredIQ TLS 1.2", "strategy": "hybrid", "top_k": 1}
    result = json.loads(search.invoke(args))
    backend.assert_called_once_with("search", args)
    assert result == {"ok": True, "results": [{
        "chunk_id": "c1", "filename": "test.txt",
        "preview": body[:450], "characters": len(body),
    }]}
    assert found["c1"]["text"] == body
    assert "evidence_id" not in result["results"][0]

    for invalid in (
        {**args, "top_k": 0},
        {**args, "top_k": True},
        {**args, "strategy": "unknown"},
        {**args, "query": " "},
        {**args, "extra": "unexpected"},
    ):
        try:
            search.invoke(invalid)
        except (ValueError, ValidationError):
            pass
        else:
            raise AssertionError("Invalid search arguments accepted")
    assert backend.call_count == 1

    backend.return_value = []
    assert json.loads(search.invoke(args)) == {"ok": True, "results": []}
    assert set(found) == {"c1"}

    backend.return_value = [
        {"chunk_id": "c2", "filename": "other.txt", "text": "Other"},
        {"chunk_id": "broken", "filename": "other.txt"},
    ]
    try:
        search.invoke({**args, "top_k": 2})
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed backend result accepted")
    assert set(found) == {"c1"}

    backend.side_effect = TimeoutError("test deadline")
    try:
        search.invoke(args)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Backend timeout swallowed")

    isolated = {}
    second = create_search_tool(Mock(return_value=[]), isolated)
    second.invoke(args)
    assert not isolated and set(found) == {"c1"}
    print("LangChain Search Tool Self Test: OK")


def main() -> None:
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
    request = initial_request(options.question)
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        def invoke_backend(operation, data):
            return worker.call(operation, data, limits.call_timeout)

        found = {}
        search = create_search_tool(invoke_backend, found)
        # Only search is currently executable.
        model = QwenControllerChatModel(
            plan_fn=lambda data: invoke_backend("plan", data),
            request_fn=lambda messages: request,
            cache=False,
        ).bind_tools([search])
        decision = model.invoke([HumanMessage(content=request["original_question"])])
        if not decision.tool_calls:
            print(json.dumps({"content": decision.content, "tool_executed": False}, indent=2))
            raise SystemExit("Controller did not select search; real search test not completed.")
        call = decision.tool_calls[0]
        if call["name"] != "search":
            raise RuntimeError("Expected a search decision")
        observation = json.loads(search.invoke(call["args"]))
        assert all(item["chunk_id"] in found for item in observation["results"])
        print(json.dumps({
            "tool_call": call,
            "observation": observation,
            "cached_documents": len(found),
            "evidence_count": 0,
            "tool_executed": True,
        }, ensure_ascii=False, indent=2))
        if not found:
            raise SystemExit("Search executed but no documents returned; retrieval not confirmed.")
        print("LangChain Search Tool GPU Test: OK")
    finally:
        worker.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
