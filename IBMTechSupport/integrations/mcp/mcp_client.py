"""MCP SDK v2: 로컬 서버 도구 조회 및 범용 호출을 검증한다."""
import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
import sys

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_PATH = Path(__file__).resolve().with_name("mcp_server.py")


def create_client() -> Client:
    """현재 Python 환경으로 MCP 서버를 별도 프로세스에서 실행한다."""
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
    )
    return Client(stdio_client(parameters))


async def discover_tools(client: Client) -> dict:
    """MCP 서버의 도구 이름 및 입력 스키마를 동적으로 조회한다."""
    tools = {}
    cursor = None
    while True:
        result = await client.list_tools(cursor=cursor)
        for tool in result.tools:
            if tool.name in tools:
                raise RuntimeError(f"Duplicate tool name: {tool.name}")
            tools[tool.name] = tool
        cursor = result.next_cursor
        if not cursor:
            return tools


async def execute_tool(client: Client, tools: dict, name: str, arguments: dict):
    """개별 도구마다 분기하지 않고 하나의 인터페이스로 실행한다."""
    if name not in tools:
        raise ValueError(f"Unknown tool: {name}")
    if not isinstance(arguments, dict):
        raise ValueError("Arguments must be a JSON object")
    result = await client.call_tool(name, arguments)
    if result.is_error:
        detail = json.dumps(
            [item.model_dump(mode="json", by_alias=True) for item in result.content],
            ensure_ascii=False,
        )[:1500]
        raise RuntimeError(f"Tool execution failed: {name}; content={detail}")
    if result.structured_content is not None:
        return result.structured_content
    return [item.model_dump(mode="json", by_alias=True) for item in result.content]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def self_test(client: Client, tools: dict):
    require({"add", "echo"}.issubset(tools), "Required demo tools not found")
    require(set(tools["add"].input_schema["properties"]) == {"a", "b"}, "Invalid add schema")
    print("Dynamic Tool Discovery / Schema: PASS")
    result = await execute_tool(client, tools, "add", {"a": 2, "b": 3})
    require(result == {"value": 5}, "Unexpected add result")
    print("add: PASS (5)")
    result = await execute_tool(client, tools, "echo", {"text": "IBMTechSupport"})
    require(result == {"text": "IBMTechSupport"}, "Unexpected echo result")
    print("echo: PASS")
    try:
        await execute_tool(client, tools, "__unknown_demo_tool__", {})
    except ValueError:
        print("Unknown Tool Blocking: PASS")
    else:
        raise RuntimeError("Unknown tool was not blocked")
    print("MCP Smoke Test: OK")


async def search_test(client: Client, tools: dict):
    """실제 MCP 검색 호출로 Hybrid 및 Stage3 검색을 검증한다."""
    require("search" in tools, "Search tool not registered")
    schema = tools["search"].input_schema
    require(set(schema["properties"]) == {"query", "strategy", "top_k"}, "Invalid search schema")
    output_schema = tools["search"].output_schema
    require(isinstance(output_schema, dict)
            and {"ok", "results"}.issubset(output_schema.get("properties", {})),
            f"Invalid search output schema: {output_schema!r}")
    print("Search Tool Discovery / Input and Output Schema: PASS")
    question = "Does StoredIQ support TLS 1.2?"
    for strategy in ("hybrid", "stage3"):
        result = await execute_tool(client, tools, "search", {
            "query": question, "strategy": strategy, "top_k": 5,
        })
        require(isinstance(result, dict) and result.get("ok") is True,
                f"Invalid search response ({strategy}, type={type(result).__name__}): "
                + json.dumps(result, ensure_ascii=False)[:1500])
        rows = result.get("results")
        require(isinstance(rows, list) and 0 < len(rows) <= 5, "Search returned no usable results")
        for row in rows:
            require(set(row) == {"chunk_id", "filename", "preview", "characters"}, "Invalid preview fields")
            require(isinstance(row["preview"], str) and len(row["preview"]) <= 450, "Invalid preview")
            require(type(row["characters"]) is int and row["characters"] >= len(row["preview"]), "Invalid document length")
        print(f"{strategy}: PASS ({len(rows)} results)")
        print(json.dumps(rows[0], ensure_ascii=False, indent=4))
    print("MCP Search Integration Test: OK")


async def read_test(client: Client, tools: dict):
    """같은 연결에서 검색, 범위 읽기, 이어 읽기 및 접근 차단을 검사한다."""
    require("read_document" in tools, "Read tool not registered")
    tool = tools["read_document"]
    require(set(tool.input_schema["properties"]) == {"chunk_id", "offset", "max_chars"},
            "Invalid read input schema")
    fields = {"ok", "evidence_id", "chunk_id", "filename", "text", "start", "end", "next_offset"}
    require(isinstance(tool.output_schema, dict) and fields == set(tool.output_schema["properties"]),
            "Invalid read output schema")
    print("Read Tool Discovery / Schema: PASS")

    async def blocked(args):
        result = await client.call_tool("read_document", args)
        require(result.is_error, "Invalid read was accepted")

    await blocked({"chunk_id": "doc_24594_chunk_0000", "offset": 0, "max_chars": 1})
    result = await execute_tool(client, tools, "search", {
        "query": "Does StoredIQ support TLS 1.2?", "strategy": "hybrid", "top_k": 5,
    })
    require(result.get("ok") is True and result.get("results"), "No search results")
    row = result["results"][0]
    require(row["characters"] > 1, "Document too short for continuation test")
    args = {"chunk_id": row["chunk_id"], "offset": 0, "max_chars": 1}
    first = await execute_tool(client, tools, "read_document", args)
    require(set(first) == fields and first["ok"] is True and first["evidence_id"] == "e1"
            and first["start"] == 0 and first["end"] == first["next_offset"] == 1
            and first["text"] == row["preview"][:1] and first["filename"] == row["filename"]
            and first["chunk_id"] == row["chunk_id"], "Invalid first read")
    second = await execute_tool(client, tools, "read_document", {
        **args, "offset": first["next_offset"], "max_chars": 6000,
    })
    require(set(second) == fields and second["ok"] is True and second["evidence_id"] == "e2"
            and second["start"] == 1 and second["end"] == 1 + len(second["text"])
            and second["end"] <= row["characters"] and second["filename"] == row["filename"]
            and second["chunk_id"] == row["chunk_id"]
            and second["next_offset"] == (second["end"] if second["end"] < row["characters"] else None)
            and (first["text"] + second["text"]).startswith(row["preview"]), "Invalid continuation")
    print("Search / Read / Continuation: PASS")
    await blocked({**args, "offset": row["characters"]})
    await blocked({**args, "chunk_id": "__not_searched__"})
    print("Unsearched Chunk / Invalid Offset Blocking: PASS")
    print(json.dumps(second, ensure_ascii=False, indent=4))
    return row["chunk_id"]


async def read_integration_test():
    async with create_client() as client:
        tools = await discover_tools(client)
        chunk_id = await read_test(client, tools)
    # 새 STDIO 프로세스에는 이전 연결의 문서와 근거가 없어야 한다.
    async with create_client() as client:
        result = await client.call_tool("read_document", {
            "chunk_id": chunk_id, "offset": 0, "max_chars": 1,
        })
        require(result.is_error, "Previous connection's document is accessible")
    print("New Connection Isolation: PASS")
    print("MCP Read Integration Test: OK")


async def run(args):
    async with asyncio.timeout(args.timeout):
        if args.read_test:
            await read_integration_test()
            return
        async with create_client() as client:
            tools = await discover_tools(client)
            if args.self_test:
                print(f"MCP SDK: {version('mcp')}")
                await self_test(client, tools)
            elif args.search_test:
                await search_test(client, tools)
            elif args.list:
                schemas = [tool.model_dump(mode="json", by_alias=True) for tool in tools.values()]
                print(json.dumps(schemas, ensure_ascii=False, indent=4))
            else:
                arguments = json.loads(args.arguments)
                result = await execute_tool(client, tools, args.call, arguments)
                print(json.dumps(result, ensure_ascii=False, indent=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--search-test", action="store_true")
    mode.add_argument("--read-test", action="store_true")
    mode.add_argument("--call", metavar="TOOL")
    parser.add_argument("--arguments", default="{}", help="Tool arguments as a JSON object")
    parser.add_argument("--timeout", type=int, default=180, help="Total client timeout in seconds")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
