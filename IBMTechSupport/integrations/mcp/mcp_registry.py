"""MCP 도구 메타데이터 및 JSON Schema를 요청 단위로 관리한다."""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
from typing import Iterable

from jsonschema import Draft202012Validator, SchemaError, ValidationError


class ToolRegistryError(ValueError):
    """잘못된 도구 이름, 스키마 또는 인자."""


def _json_copy(value):
    """JSON으로 전달 가능한 값만 허용하며 원본과 상태를 분리한다."""
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ToolRegistryError("Expected JSON-compatible data") from exc


def _check_local_references(value):
    """로컬 MCP 스키마에서 외부 리소스 참조를 사용하지 않는다."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("$ref", "$dynamicRef"):
                if not isinstance(item, str) or not item.startswith("#"):
                    raise ToolRegistryError("External schema references are not supported")
            elif key == "$id":
                # 하위 리소스 ID에 의한 외부 해석을 피한다.
                raise ToolRegistryError("Schema resource IDs are not supported")
            else:
                _check_local_references(item)
    elif isinstance(value, list):
        for item in value:
            _check_local_references(item)


def _validator(schema, name, *, input_schema=False):
    if not isinstance(schema, dict):
        raise ToolRegistryError(f"Missing or invalid schema: {name}")
    if input_schema and schema.get("type") != "object":
        raise ToolRegistryError(f"Tool input schema must be an object: {name}")
    if schema.get("$schema", Draft202012Validator.META_SCHEMA["$id"]).rstrip("#") != Draft202012Validator.META_SCHEMA["$id"].rstrip("#"):
        raise ToolRegistryError(f"Unsupported JSON Schema dialect: {name}")
    _check_local_references(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ToolRegistryError(f"Invalid JSON Schema: {name}") from exc
    return Draft202012Validator(schema)


class MCPToolRegistry:
    """도구 이름을 키로 관리한다. Tool 목록은 연결 시점의 스냅샷이다.

    Registry는 메타데이터 및 스키마만 관리한다. 실제 실행은 MCPToolSession,
    정책 및 승인 처리는 상위 Agent에서 담당한다.
    """

    def __init__(self, schemas: Iterable[dict]):
        self._tools = {}
        self._inputs = {}
        self._outputs = {}
        for raw in schemas:
            if not isinstance(raw, dict):
                raise ToolRegistryError("Invalid tool metadata")
            tool = _json_copy(raw)
            name = tool.get("name")
            if not isinstance(name, str) or not name or name != name.strip():
                raise ToolRegistryError("Invalid tool name")
            if name in self._tools:
                raise ToolRegistryError(f"Duplicate tool name: {name}")
            description = tool.get("description")
            if description is not None and not isinstance(description, str):
                raise ToolRegistryError(f"Invalid description: {name}")
            input_validator = _validator(tool.get("inputSchema"), name, input_schema=True)
            output = tool.get("outputSchema")
            output_validator = None if output is None else _validator(output, name)
            self._tools[name] = tool
            self._inputs[name] = input_validator
            self._outputs[name] = output_validator

    @classmethod
    def from_session(cls, session):
        """기존 MCP Session의 허용된 도구 목록만 등록한다."""
        registry = cls(session.tool_schemas())
        if set(registry.tool_names) != set(session.tool_names):
            raise ToolRegistryError("Session tool names and schemas differ")
        return registry

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def get_tool(self, name: str) -> dict:
        if not isinstance(name, str) or name not in self._tools:
            raise ToolRegistryError(f"Unknown or disallowed tool: {name!r}")
        return deepcopy(self._tools[name])

    def tool_schemas(self) -> list[dict]:
        """MCP 원본 메타데이터의 복사본을 반환한다."""
        return [self.get_tool(name) for name in self.tool_names]

    def validate_arguments(self, name: str, arguments: dict) -> dict:
        """입력 JSON Schema와 일치하는 인자만 반환한다."""
        self.get_tool(name)
        if not isinstance(arguments, dict):
            raise ToolRegistryError("Tool arguments must be an object")
        data = _json_copy(arguments)
        try:
            self._inputs[name].validate(data)
        except ValidationError as exc:
            raise ToolRegistryError(f"Invalid arguments for {name}: {exc.message}") from exc
        return data

    def validate_result(self, name: str, result):
        """출력 스키마를 제공하는 도구의 결과를 검사한다.

        스키마가 없는 도구는 검증하지 않으며, 의미적 성공이나 근거 검증은
        별도의 도구 정책 및 검증기가 담당한다.
        """
        self.get_tool(name)
        data = _json_copy(result)
        validator = self._outputs[name]
        if validator is not None:
            try:
                validator.validate(data)
            except ValidationError as exc:
                raise ToolRegistryError(f"Invalid result for {name}: {exc.message}") from exc
        return data


def _expect_error(fn, *args):
    try:
        fn(*args)
    except ToolRegistryError:
        return
    raise AssertionError("Expected ToolRegistryError")


def fixture_test():
    """SDK와 GPU 없이 등록, 스키마 검증, 상태 격리 및 확장을 검사한다."""
    add = {
        "name": "add", "description": "Add two integers",
        "inputSchema": {"type": "object", "properties": {
            "a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"], "additionalProperties": False},
        "outputSchema": {"type": "object", "properties": {"value": {"type": "integer"}},
                         "required": ["value"]},
    }
    registry = MCPToolRegistry([add])
    assert registry.tool_names == ("add",)
    assert registry.validate_arguments("add", {"a": 2, "b": 3}) == {"a": 2, "b": 3}
    assert registry.validate_result("add", {"value": 5}) == {"value": 5}
    for args in ({"a": 2}, {"a": True, "b": 3}, {"a": "2", "b": 3},
                 {"a": 2, "b": 3, "extra": 1}, []):
        _expect_error(registry.validate_arguments, "add", args)
    _expect_error(registry.validate_arguments, "unknown", {})
    _expect_error(registry.validate_result, "add", {"value": "5"})
    print("Registry / Input and Output Validation: PASS")

    _expect_error(MCPToolRegistry, [add, add])
    _expect_error(MCPToolRegistry, [{**add, "inputSchema": {"type": "wrong"}}])
    _expect_error(MCPToolRegistry, [{**add, "inputSchema": {"type": "object", "$ref": "https://example.org/schema"}}])
    _expect_error(MCPToolRegistry, [{**add, "inputSchema": {"type": "object", "required": 1}}])
    registry.get_tool("add")["inputSchema"].clear()
    add["description"] = "changed"
    assert registry.get_tool("add")["description"] == "Add two integers"
    print("Duplicate / Invalid Schema / Metadata Isolation: PASS")

    # 새 도구를 추가해도 Registry의 구현은 수정하지 않는다.
    extra = {"name": "new_tool", "description": "New tool", "inputSchema": {"type": "object"}}
    expanded = MCPToolRegistry([*registry.tool_schemas(), extra])
    assert expanded.tool_names == ("add", "new_tool")
    assert expanded.validate_arguments("new_tool", {"text": "example"}) == {"text": "example"}
    assert expanded.validate_result("new_tool", [{"type": "text", "text": "ok"}]) == [{"type": "text", "text": "ok"}]
    assert registry.tool_names == ("add",)
    print("Dynamic Tool Extension / Snapshot Isolation: PASS")
    print("MCP Registry Fixture Test: OK")


async def self_test():
    """실제 STDIO 연결에서 도구를 조회하고 범용 스키마 검증을 확인한다."""
    from .mcp_session import open_tool_session

    allowed = {"add", "echo", "server_info", "search", "read_document"}
    async with open_tool_session(allowed_tools=allowed) as session:
        registry = MCPToolRegistry.from_session(session)
        assert set(registry.tool_names) == allowed
        for name, args in (("add", {"a": 2, "b": 3}),
                           ("echo", {"text": "IBMTechSupport"}), ("server_info", {})):
            result = await session.call_tool(name, registry.validate_arguments(name, args))
            result = registry.validate_result(name, result)
            if name == "add":
                assert result == {"value": 5}
            elif name == "echo":
                assert result == {"text": "IBMTechSupport"}
            else:
                assert result["service"] == "IBMTechSupport-MCP"
        registry.validate_arguments("search", {"query": "StoredIQ TLS", "strategy": "hybrid", "top_k": 5})
        registry.validate_arguments("read_document", {"chunk_id": "test", "offset": 0, "max_chars": 100})
        for name in ("search", "read_document"):
            assert isinstance(registry.get_tool(name)["outputSchema"], dict)
        print("Live Discovery / Generic Schema Validation: PASS")
    async with open_tool_session(allowed_tools={"search", "read_document"}) as session:
        registry = MCPToolRegistry.from_session(session)
        assert set(registry.tool_names) == {"search", "read_document"}
        _expect_error(registry.validate_arguments, "add", {"a": 2, "b": 3})
        print("Agent Tool Allowlist: PASS")
    print("MCP Registry Self Test: OK")


async def list_tools():
    from .mcp_session import open_tool_session

    async with open_tool_session() as session:
        registry = MCPToolRegistry.from_session(session)
        print(json.dumps(registry.tool_schemas(), ensure_ascii=False, indent=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-test", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.fixture_test:
        fixture_test()
    else:
        asyncio.run(self_test() if args.self_test else list_tools())


if __name__ == "__main__":
    main()
