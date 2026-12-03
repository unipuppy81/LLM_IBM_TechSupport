from importlib.metadata import version

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool


class SmokeTestModel(BaseChatModel):
    """Deterministic model used only to test Agent tool dispatch."""

    @property
    def _llm_type(self) -> str:
        return "ibm-agent-smoke-test"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        observations = [message for message in messages if isinstance(message, ToolMessage)]

        if not observations:
            message = AIMessage(
                content="",
                tool_calls=[{
                    "name": "search",
                    "args": {"query": "StoredIQ TLS 1.2"},
                    "id": "search-1",
                    "type": "tool_call",
                }],
            )
        elif len(observations) == 1:
            assert observations[-1].tool_call_id == "search-1"
            assert observations[-1].content == "chunk-1"
            message = AIMessage(
                content="",
                tool_calls=[{
                    "name": "read_document",
                    "args": {"chunk_id": "chunk-1"},
                    "id": "read-1",
                    "type": "tool_call",
                }],
            )
        elif len(observations) == 2:
            assert observations[-1].tool_call_id == "read-1"
            assert observations[-1].content == "Example evidence."
            message = AIMessage(content="Example answer.")
        else:
            raise AssertionError("Unexpected tool loop")

        return ChatResult(generations=[ChatGeneration(message=message)])


def self_test() -> None:
    calls = []

    @tool
    def search(query: str) -> str:
        """Return a matching test document ID."""
        calls.append(("search", query))
        return "chunk-1"

    @tool
    def read_document(chunk_id: str) -> str:
        """Read a test document by its ID."""
        calls.append(("read_document", chunk_id))
        if chunk_id != "chunk-1":
            raise ValueError("Unknown document")
        return "Example evidence."

    agent = create_agent(
        model=SmokeTestModel(),
        tools=[search, read_document],
        system_prompt="Search, read the evidence, and answer the question.",
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Does StoredIQ support TLS 1.2?"}]},
        config={"recursion_limit": 20},
    )

    messages = result["messages"]
    assert calls == [
        ("search", "StoredIQ TLS 1.2"),
        ("read_document", "chunk-1"),
    ]
    assert isinstance(messages[-1], AIMessage)
    assert not messages[-1].tool_calls
    assert messages[-1].content == "Example answer."
    assert len([message for message in messages if isinstance(message, ToolMessage)]) == 2

    print("LangChain:", version("langchain"))
    print("LangChain Core:", version("langchain-core"))
    print("LangGraph:", version("langgraph"))
    print("Tool Execution: search -> read_document")
    print("Final Answer:", messages[-1].content)
    print("LangChain Agent Smoke Test: OK")


if __name__ == "__main__":
    self_test()
