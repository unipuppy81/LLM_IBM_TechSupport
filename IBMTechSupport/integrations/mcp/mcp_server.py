"""IBMTechSupport MCP Server: 도구 등록 및 STDIO 실행 진입점."""
from mcp.server import MCPServer

if __package__:
    from .mcp_search import register_search_tool
    from .mcp_read import DocumentState, register_read_tool
else:
    from mcp_search import register_search_tool
    from mcp_read import DocumentState, register_read_tool


SERVER_NAME = "IBMTechSupport-MCP"


def register_demo_tools(server: MCPServer) -> None:
    """기존 통신 검증용 도구를 등록한다."""

    @server.tool()
    def add(a: int, b: int) -> dict[str, int]:
        """Add two integers and return their sum."""
        return {"value": a + b}

    @server.tool()
    def echo(text: str) -> dict[str, str]:
        """Return the supplied text unchanged."""
        return {"text": text}


def register_service_tools(server: MCPServer) -> None:
    """서버 자체의 진단용 도구를 등록한다."""

    @server.tool()
    def server_info() -> dict[str, str]:
        """Return the MCP service identity and transport information."""
        return {
            "service": SERVER_NAME,
            "transport": "stdio",
            "status": "running",
        }


def create_server() -> MCPServer:
    """도구 등록과 서버 생성을 분리한다. 모델이나 인덱스는 로드하지 않는다."""
    server = MCPServer(SERVER_NAME)
    register_service_tools(server)
    register_demo_tools(server)
    state = DocumentState()
    register_search_tool(server, search_fn=state.search)
    register_read_tool(server, state)
    return server


def main() -> None:
    """STDIO 서버를 실행한다. stdout은 MCP 메시지 전용이다."""
    server = create_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
