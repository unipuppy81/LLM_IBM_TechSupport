"""Agent에서 재사용할 요청 단위 MCP 세션. 한 질문에 한 STDIO 연결을 사용한다."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import math
from typing import Iterable


class MCPToolSession:
    """연결된 MCP Client의 도구 목록과 범용 호출 인터페이스를 제공한다.

    세션을 연 asyncio task에서 순차적으로 사용한다. 시간 초과 또는
    취소 이후에는 결과가 불확실하므로 같은 세션을 재사용하지 않는다.
    """

    def __init__(self, client, tools, execute, *, call_timeout):
        self._client = client
        self._tools = dict(tools)
        self._execute = execute
        self._call_timeout = call_timeout
        self._owner = asyncio.current_task()
        self._closed = False
        self._failed = False

    def _check(self):
        if self._closed or self._failed:
            raise RuntimeError("MCP session is closed or invalidated")
        if asyncio.current_task() is not self._owner:
            raise RuntimeError("Use MCP session from its owning asyncio task")

    @property
    def tool_names(self) -> tuple[str, ...]:
        self._check()
        return tuple(self._tools)

    def tool_schemas(self) -> list[dict]:
        self._check()
        return [deepcopy(tool.model_dump(mode="json", by_alias=True))
                for tool in self._tools.values()]

    async def call_tool(self, name: str, arguments: dict, *, timeout=None):
        """공통 호출 경로. 미등록 또는 허용되지 않은 도구는 전송하지 않는다."""
        self._check()
        if not isinstance(name, str) or name not in self._tools:
            raise ValueError(f"Unknown or disallowed tool: {name!r}")
        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a JSON object")
        limit = self._call_timeout if timeout is None else min(
            self._call_timeout, _positive_timeout(timeout))
        try:
            async with asyncio.timeout(limit):
                return await self._execute(self._client, self._tools, name, arguments)
        except (TimeoutError, asyncio.CancelledError):
            self._failed = True
            raise


def _positive_timeout(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("Timeout must be a positive finite number")
    return float(value)


@asynccontextmanager
async def open_tool_session(*, allowed_tools: Iterable[str] | None = None,
                            call_timeout=90.0, discovery_timeout=30.0,
                            _backend=None):
    """STDIO 연결을 열고 도구를 조회한 뒤 요청 종료 시 연결을 정리한다.

    allowed_tools=None이면 조회된 도구 전체를 노출한다. 운영 Agent에서는
    명시적인 허용 목록을 전달한다. 검색과 읽기는 반드시 같은 세션에서 한다.
    _backend는 자체 테스트를 위한 의존성 주입 전용이다.
    """
    call_timeout = _positive_timeout(call_timeout)
    discovery_timeout = _positive_timeout(discovery_timeout)
    allowed = None
    if allowed_tools is not None:
        if isinstance(allowed_tools, str):
            raise ValueError("allowed_tools must be an iterable of tool names")
        allowed = set(allowed_tools)
        if not all(isinstance(name, str) and name for name in allowed):
            raise ValueError("Invalid allowed tool name")
    if _backend is None:
        from .mcp_client import create_client, discover_tools, execute_tool
    else:
        create_client, discover_tools, execute_tool = _backend

    # SDK의 AnyIO context manager는 같은 task에서 진입하고 종료해야 한다.
    # 연결 전체의 수명과 도구 호출은 이 context 안에서 유지한다.
    async with create_client() as client:
        async with asyncio.timeout(discovery_timeout):
            discovered = await discover_tools(client)
        if allowed is not None:
            missing = allowed - discovered.keys()
            if missing:
                raise RuntimeError(f"Required MCP tools not found: {sorted(missing)}")
            discovered = {name: tool for name, tool in discovered.items() if name in allowed}
        session = MCPToolSession(client, discovered, execute_tool, call_timeout=call_timeout)
        try:
            yield session
        finally:
            session._closed = True


async def _expect_error(error, operation):
    try:
        await operation()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


async def fixture_test():
    """SDK 없이 세션 수명, 허용 목록, 공통 호출 및 시간 제한을 검사한다."""
    events = []

    class Tool:
        def __init__(self, name):
            self.name = name

        def model_dump(self, **kwargs):
            return {"name": self.name, "inputSchema": {"type": "object"}}

    @asynccontextmanager
    async def connect():
        events.append("open")
        try:
            yield object()
        finally:
            events.append("close")

    async def discover(client):
        events.append("discover")
        return {name: Tool(name) for name in ("echo", "slow", "hidden")}

    async def execute(client, tools, name, arguments):
        events.append(name)
        if name == "slow":
            await asyncio.sleep(1)
        return dict(arguments)

    backend = (connect, discover, execute)
    async with open_tool_session(allowed_tools={"echo", "slow"}, _backend=backend) as session:
        assert set(session.tool_names) == {"echo", "slow"}
        schemas = session.tool_schemas()
        schemas[0]["inputSchema"].clear()
        assert session.tool_schemas()[0]["inputSchema"] == {"type": "object"}
        assert await session.call_tool("echo", {"text": "test"}) == {"text": "test"}
        await _expect_error(ValueError, lambda: session.call_tool("hidden", {}))
        await _expect_error(ValueError, lambda: session.call_tool("echo", []))
        await _expect_error(TimeoutError, lambda: session.call_tool("slow", {}, timeout=0.01))
        await _expect_error(RuntimeError, lambda: session.call_tool("echo", {}))
    await _expect_error(RuntimeError, lambda: session.call_tool("echo", {}))
    assert events == ["open", "discover", "echo", "slow", "close"]
    print("Session Lifecycle / Allowed Tools / Timeout: PASS")
    try:
        async with open_tool_session(allowed_tools={"missing"}, _backend=backend):
            raise AssertionError("Missing tool accepted")
    except RuntimeError as error:
        assert "Required MCP tools not found" in str(error)
    assert events[-3:] == ["open", "discover", "close"]
    print("Discovery Failure / Cleanup: PASS")
    print("MCP Session Fixture Test: OK")


async def self_test():
    """실제 STDIO 서버로 GPU 없이 공통 호출과 연결 종료를 확인한다."""
    async with open_tool_session(allowed_tools={"add", "echo", "server_info"}) as session:
        assert set(session.tool_names) == {"add", "echo", "server_info"}
        assert {s["name"] for s in session.tool_schemas()} == set(session.tool_names)
        assert await session.call_tool("add", {"a": 2, "b": 3}) == {"value": 5}
        assert await session.call_tool("echo", {"text": "IBMTechSupport"}) == {"text": "IBMTechSupport"}
        info = await session.call_tool("server_info", {})
        assert info["service"] == "IBMTechSupport-MCP"
        await _expect_error(ValueError, lambda: session.call_tool("search", {}))
        print("MCP Session Discovery / Generic Invocation / Allowed Tools: PASS")
    await _expect_error(RuntimeError, lambda: session.call_tool("echo", {}))
    print("Session Close: PASS")
    print("MCP Session Self Test: OK")


async def read_test():
    """새 공통 호출 인터페이스를 사용한 실제 GPU 검색 및 읽기 검증."""
    async with open_tool_session(allowed_tools={"search", "read_document"}) as session:
        result = await session.call_tool("search", {
            "query": "Does StoredIQ support TLS 1.2?", "strategy": "hybrid", "top_k": 5,
        })
        assert result["ok"] and result["results"]
        row = result["results"][0]
        result = await session.call_tool("read_document", {
            "chunk_id": row["chunk_id"], "offset": 0, "max_chars": 6000,
        })
        assert result["ok"] and result["evidence_id"] == "e1"
        assert result["chunk_id"] == row["chunk_id"] and result["text"]
        assert result["text"].startswith(row["preview"])
        print("MCP Session Search / Read: PASS")
        print(f"Source: {result['filename']} / {result['chunk_id']}")
    print("MCP Session Integration Test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-test", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--read-test", action="store_true")
    args = parser.parse_args()
    operation = fixture_test if args.fixture_test else self_test if args.self_test else read_test
    asyncio.run(operation())


if __name__ == "__main__":
    main()
