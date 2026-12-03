"""검증된 MCP 행동을 실행하고 요청별 검색/근거 상태를 갱신한다."""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy

from .mcp_controller import AGENT_TOOLS, build_request, validate_action
from .mcp_registry import MCPToolRegistry
from .mcp_session import open_tool_session


class DispatcherError(RuntimeError):
    """도구 실행 또는 응답 검증 실패. 세션 재사용이 금지된다."""


class MCPToolDispatcher:
    """한 질문, 한 MCP 세션에서 순차적으로 사용한다.

    실행 경로는 모든 도구에 공통이다. Search/Read 결과만 기존 IBM
    근거 정책에 맞게 별도로 해석한다. 새 도구는 명시적으로 허용해야
    하며, 일반 도구의 결과가 자동으로 IBM 답변 근거가 되지는 않는다.
    """

    def __init__(self, question, session, *, enabled_tools=AGENT_TOOLS):
        self._session = session
        self.registry = MCPToolRegistry.from_session(session)
        if isinstance(enabled_tools, str):
            raise ValueError("Expected a collection of tool names")
        self._enabled = frozenset(enabled_tools)
        initial = build_request(question, self.registry, enabled_tools=self._enabled)
        self._question = initial["question"]
        self._found = {}
        self._evidence = {}
        self._history = []
        self._failed = False
        self._owner = asyncio.current_task()
        if self._owner is None:
            raise RuntimeError("Construct dispatcher inside its owning asyncio task")

    def _check(self):
        if asyncio.current_task() is not self._owner:
            raise RuntimeError("Use dispatcher from its owning asyncio task")
        if self._failed:
            raise DispatcherError("Dispatcher invalidated; close its MCP session")

    def snapshot(self):
        """호출자가 내부 상태를 변경하지 못하도록 복사본을 반환한다."""
        return deepcopy({"found": self._found, "evidence": self._evidence,
                         "history": self._history})

    def request(self, *, remaining_tool_calls=6):
        """현재 검증된 관측값으로 다음 Controller 입력을 만든다."""
        self._check()
        return build_request(self._question, self.registry,
                             **self.snapshot(), enabled_tools=self._enabled,
                             remaining_tool_calls=remaining_tool_calls)

    def _apply_search(self, args, result, found):
        if (not isinstance(result, dict) or result.get("ok") is not True
                or not isinstance(result.get("results"), list)
                or len(result["results"]) > args["top_k"]):
            raise ValueError("Invalid search result")
        seen = set()
        for row in result["results"]:
            if not isinstance(row, dict) or set(row) != {"chunk_id", "filename", "preview", "characters"}:
                raise ValueError("Invalid search preview")
            chunk_id = row["chunk_id"]
            size = row["characters"]
            if (not isinstance(chunk_id, str) or not chunk_id.strip()
                    or not isinstance(row["filename"], str) or not row["filename"].strip()
                    or not isinstance(row["preview"], str) or type(size) is not int
                    or len(row["preview"]) != min(size, 450) or size < 0
                    or chunk_id in seen):
                raise ValueError("Invalid or duplicate search document")
            if chunk_id in found and found[chunk_id] != row:
                raise ValueError("Conflicting search document")
            seen.add(chunk_id)
            found[chunk_id] = deepcopy(row)
        if len(found) > 60:
            raise ValueError("Search cache limit exceeded")

    def _apply_read(self, args, result, found, evidence):
        fields = {"ok", "evidence_id", "chunk_id", "filename", "text", "start", "end", "next_offset"}
        if not isinstance(result, dict) or set(result) != fields or result["ok"] is not True:
            raise ValueError("Invalid read result")
        doc = found[args["chunk_id"]]
        text = result["text"]
        start, end = result["start"], result["end"]
        expected_end = min(args["offset"] + args["max_chars"], doc["characters"])
        if (result["chunk_id"] != args["chunk_id"] or result["filename"] != doc["filename"]
                or type(start) is not int or type(end) is not int or start != args["offset"]
                or end != expected_end or start >= end or not isinstance(text, str)
                or len(text) != end - start):
            raise ValueError("Read result does not match request or searched document")
        expected_next = end if end < doc["characters"] else None
        if result["next_offset"] != expected_next or (expected_next is not None and type(result["next_offset"]) is not int):
            raise ValueError("Invalid continuation offset")
        overlap = min(end, len(doc["preview"])) - start
        if overlap > 0 and text[:overlap] != doc["preview"][start:start + overlap]:
            raise ValueError("Read text conflicts with search preview")
        eid = result["evidence_id"]
        if not isinstance(eid, str) or not eid.strip() or eid in evidence:
            raise ValueError("Invalid or duplicate evidence ID")
        if sum(len(item["text"]) for item in evidence.values()) + len(text) > 16000:
            raise ValueError("Evidence budget exceeded")
        evidence[eid] = {key: deepcopy(value) for key, value in result.items()
                         if key not in {"ok", "evidence_id"}}

    async def dispatch(self, action, *, remaining_tool_calls=6, timeout=None):
        """실행 전 행동을 검증하고, 성공한 결과만 상태에 반영한다.

        서버 호출 이후 오류가 나면 서버/클라이언트 상태 일치 여부를
        보장할 수 없으므로 이 Dispatcher와 세션을 폐기해야 한다.
        """
        request = self.request(remaining_tool_calls=remaining_tool_calls)
        action = validate_action(action, request, self.registry)
        if action["type"] != "tool_call":
            raise ValueError("Final/refuse is not an MCP tool action")
        name, args = action["name"], action["arguments"]
        if name == "read_document":
            size = self._found[args["chunk_id"]]["characters"]
            if args["offset"] >= size:
                raise ValueError("Offset outside searched chunk")
            length = min(args["max_chars"], size - args["offset"])
            if sum(len(item["text"]) for item in self._evidence.values()) + length > 16000:
                raise ValueError("Evidence budget exceeded")
        try:
            # 모든 MCP Tool에 동일한 호출 경로를 사용한다.
            result = await self._session.call_tool(name, args, timeout=timeout)
            result = self.registry.validate_result(name, result)
            found, evidence = deepcopy(self._found), deepcopy(self._evidence)
            if name == "search":
                self._apply_search(args, result, found)
            elif name == "read_document":
                self._apply_read(args, result, found, evidence)
            record = deepcopy({"action": action, "observation": result})
        except asyncio.CancelledError:
            self._failed = True
            raise
        except TimeoutError:
            self._failed = True
            raise
        except Exception as exc:
            self._failed = True
            raise DispatcherError(f"MCP tool execution or response validation failed: {name}") from exc
        self._found, self._evidence = found, evidence
        self._history.append(record)
        return deepcopy(result)


def tool_action(name, arguments):
    return {"type": "tool_call", "name": name, "arguments": arguments}


QUESTION = "Does StoredIQ support TLS 1.2?"


def search_action():
    return tool_action("search", {"query": QUESTION, "strategy": "hybrid", "top_k": 1})


def read_action(chunk_id):
    return tool_action("read_document", {"chunk_id": chunk_id, "offset": 0, "max_chars": 6000})


async def expect_error(error, operation):
    try:
        await operation()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


async def fixture_test():
    """실제 SDK 또는 모델 없이 범용 실행과 결과 정책을 검증한다."""
    def schema(name, props, output):
        return {"name": name, "inputSchema": {"type": "object", "properties": props,
                "required": list(props), "additionalProperties": False}, "outputSchema": output}

    schemas = [
        schema("search", {"query": {"type": "string"}, "strategy": {"enum": ["hybrid", "stage3"]},
                          "top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
               {"type": "object", "required": ["ok", "results"]}),
        schema("read_document", {"chunk_id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
                                  "max_chars": {"type": "integer", "minimum": 1, "maximum": 6000}},
               {"type": "object", "required": ["ok", "evidence_id", "text"]}),
        schema("new_tool", {"value": {"type": "integer"}},
               {"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]}),
    ]
    text = "StoredIQ supports TLS 1.2."

    class FakeSession:
        tool_names = tuple(row["name"] for row in schemas)

        def __init__(self):
            self.calls = []
            self.failure = None
            self.bad_read = False

        def tool_schemas(self):
            return deepcopy(schemas)

        async def call_tool(self, name, args, *, timeout=None):
            self.calls.append((name, deepcopy(args)))
            if self.failure is not None:
                raise self.failure
            if name == "search":
                return {"ok": True, "results": [{"chunk_id": "c1", "filename": "a.txt",
                                                  "preview": text, "characters": len(text)}]}
            if name == "read_document":
                return {"ok": True, "evidence_id": "e1", "chunk_id": "c1", "filename": "a.txt",
                        "text": text if not self.bad_read else "X" * len(text),
                        "start": 0, "end": len(text), "next_offset": None}
            return {"value": args["value"]}

    session = FakeSession()
    dispatcher = MCPToolDispatcher(QUESTION, session)
    await expect_error(ValueError, lambda: dispatcher.dispatch(read_action("c1")))
    await expect_error(ValueError, lambda: dispatcher.dispatch(tool_action("new_tool", {"value": 1})))
    await expect_error(ValueError, lambda: dispatcher.dispatch(search_action(), remaining_tool_calls=0))
    await expect_error(ValueError, lambda: dispatcher.dispatch({"type": "final", "answer": "INSUFFICIENT_INFORMATION", "evidence_ids": []}))
    assert not session.calls
    print("Action / Schema / State / Allowlist Blocking: PASS")
    result = await dispatcher.dispatch(search_action())
    assert not dispatcher.snapshot()["evidence"]
    result["results"].clear()
    assert "c1" in dispatcher.request()["found"]
    await dispatcher.dispatch(read_action("c1"))
    request = dispatcher.request()
    assert request["evidence"]["e1"]["text"] == text and "final" in request["allowed_actions"]
    request["history"].clear()
    assert len(dispatcher.snapshot()["history"]) == 2
    other = MCPToolDispatcher(QUESTION, FakeSession())
    assert not other.snapshot()["found"] and not other.snapshot()["evidence"]
    print("Search / Read / Evidence / Snapshot Isolation: PASS")
    extended = MCPToolDispatcher(QUESTION, FakeSession(), enabled_tools={"new_tool"})
    assert await extended.dispatch(tool_action("new_tool", {"value": 9})) == {"value": 9}
    assert not extended.snapshot()["evidence"]
    print("Generic Tool Extension: PASS")
    session = FakeSession()
    broken = MCPToolDispatcher(QUESTION, session)
    await broken.dispatch(search_action())
    before = broken.snapshot()
    session.bad_read = True
    await expect_error(DispatcherError, lambda: broken.dispatch(read_action("c1")))
    assert broken.snapshot() == before
    await expect_error(DispatcherError, lambda: broken.dispatch(search_action()))
    session = FakeSession()
    session.failure = TimeoutError("fixture")
    broken = MCPToolDispatcher(QUESTION, session)
    await expect_error(TimeoutError, lambda: broken.dispatch(search_action()))
    assert not broken.snapshot()["history"]
    await expect_error(DispatcherError, lambda: broken.dispatch(search_action()))
    print("Malformed Result / Timeout / Atomic State: PASS")
    print("MCP Dispatcher Fixture Test: OK")


async def self_test():
    async with open_tool_session(allowed_tools={"add", "echo"}) as session:
        dispatcher = MCPToolDispatcher("Test demo tools", session, enabled_tools={"add", "echo"})
        assert await dispatcher.dispatch(tool_action("add", {"a": 2, "b": 3})) == {"value": 5}
        assert await dispatcher.dispatch(tool_action("echo", {"text": "MCP"})) == {"text": "MCP"}
        await expect_error(ValueError, lambda: dispatcher.dispatch(tool_action("add", {"a": "bad", "b": 3})))
        await expect_error(ValueError, lambda: dispatcher.dispatch(tool_action("server_info", {})))
        assert len(dispatcher.snapshot()["history"]) == 2
        assert not dispatcher.snapshot()["evidence"]
    print("MCP Dispatcher Generic Invocation / Schema: PASS")
    print("MCP Dispatcher Self Test: OK")


async def read_test():
    async with open_tool_session(allowed_tools=AGENT_TOOLS) as session:
        dispatcher = MCPToolDispatcher(QUESTION, session)
        result = await dispatcher.dispatch(search_action())
        assert result["results"], "Search returned no results"
        row = result["results"][0]
        assert not dispatcher.snapshot()["evidence"]
        result = await dispatcher.dispatch(read_action(row["chunk_id"]))
        request = dispatcher.request()
        assert result["evidence_id"] in request["evidence"] and "final" in request["allowed_actions"]
        assert len(request["history"]) == 2
        print("MCP Dispatcher Search / Read / Controller State: PASS")
        print(f"Source: {result['filename']} / {result['chunk_id']}")
    print("MCP Dispatcher Integration Test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-test", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--read-test", action="store_true")
    args = parser.parse_args()
    asyncio.run(fixture_test() if args.fixture_test else self_test() if args.self_test else read_test())


if __name__ == "__main__":
    main()
