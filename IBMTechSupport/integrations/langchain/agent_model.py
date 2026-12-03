from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT / "scripts"
ABSTAIN = "INSUFFICIENT_INFORMATION"
SUPPORTED_TOOLS = {"search", "read_document"}


def load_native_controller():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))

    from agent import agent_tool_calling

    return agent_tool_calling


class ControllerActionError(ValueError):
    """An invalid model decision, distinct from a backend failure."""


class QwenControllerChatModel(BaseChatModel):
    """Convert a native controller decision into one LangChain AIMessage."""

    plan_fn: Callable[[dict], dict] = Field(exclude=True, repr=False)
    request_fn: Callable[[list[BaseMessage]], dict] = Field(exclude=True, repr=False)
    bound_tool_names: tuple[str, ...] = ()

    @property
    def _llm_type(self) -> str:
        return "ibm-qwen-v1-controller"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        if tool_choice not in (None, "auto"):
            raise ValueError("The native controller supports automatic tool selection only")

        names = []
        for tool in tools:
            schema = convert_to_openai_tool(tool)
            name = schema["function"]["name"]
            if name not in SUPPORTED_TOOLS:
                raise ValueError(f"Unsupported controller tool: {name}")
            names.append(name)

        if len(names) != len(set(names)):
            raise ValueError("Duplicate controller tools")

        return self.model_copy(update={"bound_tool_names": tuple(names)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if stop:
            raise ValueError("Custom stop sequences are not supported")

        native = load_native_controller()
        request = self.request_fn(messages)
        allowed = set(request["state"]["allowed_actions"])

        # The caller owns the request state and tool budget. Never invent evidence.
        if not allowed.intersection(SUPPORTED_TOOLS).issubset(self.bound_tool_names):
            raise ValueError("Controller state exposes an unbound tool")

        # Backend errors and timeouts propagate without becoming model refusals.
        response = self.plan_fn(request)

        try:
            if response.get("finish_reason") != "eos":
                raise ControllerActionError("Controller did not finish normally")
            if response.get("generation_error"):
                raise ControllerActionError(response["generation_error"])

            action = native.parse_action(response["raw"])

            if action["type"] == "tool_call":
                name = action["name"]
                if name not in allowed or name not in self.bound_tool_names:
                    raise ControllerActionError("Tool unavailable in the current state")

                message = AIMessage(
                    content="",
                    tool_calls=[{
                        "name": name,
                        "args": action["arguments"],
                        "id": f"call_{uuid4().hex}",
                        "type": "tool_call",
                    }],
                )
            else:
                answer = action["answer"]
                evidence_ids = action["evidence_ids"]
                available_ids = set(request["state"]["available_evidence_ids"])

                if answer == ABSTAIN:
                    if "refuse" not in allowed or evidence_ids:
                        raise ControllerActionError("Invalid refusal")
                elif (
                    "final" not in allowed
                    or ABSTAIN in answer
                    or not evidence_ids
                    or not set(evidence_ids).issubset(available_ids)
                ):
                    raise ControllerActionError("Answer must cite actually read evidence")

                # This is a candidate only. The Agent must verify it before publishing.
                message = AIMessage(
                    content=answer,
                    additional_kwargs={"evidence_ids": evidence_ids},
                )
        except (ValueError, TypeError, KeyError) as error:
            if isinstance(error, ControllerActionError):
                raise
            raise ControllerActionError(str(error)) from error

        input_tokens = response.get("input_tokens")
        output_tokens = response.get("output_tokens")
        if (
            type(input_tokens) is int
            and type(output_tokens) is int
            and input_tokens >= 0
            and output_tokens >= 0
        ):
            message.usage_metadata = {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            }

        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_schemas() -> list[dict]:
    """Tool definitions for the adapter test; actual execution is added later."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search IBM documents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "strategy": {"type": "string", "enum": ["hybrid", "stage3"]},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["query", "strategy", "top_k"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_document",
                "description": "Read a previously retrieved IBM document.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                        "max_chars": {"type": "integer", "minimum": 1, "maximum": 6000},
                    },
                    "required": ["chunk_id", "offset", "max_chars"],
                },
            },
        },
    ]


def initial_request(question: str) -> dict:
    native = load_native_controller()
    question = native.text_arg(question, "question", 6000)
    state = native.action_state({}, {}, native.Limits().max_tool_calls)
    return {
        "original_question": question,
        "tools": [tool for tool in native.TOOLS if tool["name"] in state["allowed_actions"]],
        "state": state,
        "history": [],
        "remaining_tool_calls": state["remaining_tool_calls"],
    }


def self_test() -> None:
    from unittest.mock import Mock

    request = initial_request("Does StoredIQ support TLS 1.2?")
    search_action = {
        "type": "tool_call",
        "name": "search",
        "arguments": {"query": "StoredIQ TLS 1.2", "strategy": "stage3", "top_k": 3},
    }

    def response(action):
        return {
            "raw": json.dumps(action),
            "finish_reason": "eos",
            "generation_error": None,
            "input_tokens": 20,
            "output_tokens": 5,
        }

    plan = Mock(return_value=response(search_action))
    model = QwenControllerChatModel(
        plan_fn=plan,
        request_fn=lambda messages: request,
        cache=False,
    )
    bound = model.bind_tools(tool_schemas())
    assert model.bound_tool_names == ()
    messages = [HumanMessage(content=request["original_question"])]
    result = bound.invoke(messages)
    assert result.content == ""
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0]["name"] == "search"
    assert result.tool_calls[0]["args"] == search_action["arguments"]
    assert result.usage_metadata["total_tokens"] == 25
    plan.assert_called_once_with(request)

    def expect_invalid(action):
        plan.return_value = response(action)
        try:
            bound.invoke(messages)
        except ControllerActionError:
            return
        raise AssertionError("Invalid controller action was accepted")

    expect_invalid({"type": "tool_call", "name": "read_document", "arguments": {
        "chunk_id": "c1", "offset": 0, "max_chars": 1000,
    }})
    expect_invalid({"type": "final", "answer": "Unsupported.", "evidence_ids": ["e1"]})
    expect_invalid({"type": "final", "answer": ABSTAIN, "evidence_ids": ["e1"]})

    native = load_native_controller()
    request["state"] = native.action_state({"c1": {}}, {"e1": {}}, 4)
    plan.return_value = response({"type": "tool_call", "name": "read_document", "arguments": {
        "chunk_id": "c1", "offset": 0, "max_chars": 1000,
    }})
    assert bound.invoke(messages).tool_calls[0]["name"] == "read_document"

    plan.return_value = response({"type": "final", "answer": "Example answer.", "evidence_ids": ["e1"]})
    result = bound.invoke(messages)
    assert result.content == "Example answer."
    assert result.additional_kwargs["evidence_ids"] == ["e1"]
    assert not result.tool_calls

    plan.return_value = response({"type": "final", "answer": ABSTAIN, "evidence_ids": []})
    assert bound.invoke(messages).content == ABSTAIN

    plan.side_effect = TimeoutError("test deadline")
    try:
        bound.invoke(messages)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Timeout was swallowed")

    print("LangChain Qwen Controller Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    native = load_native_controller()
    request = initial_request(args.question)
    limits = native.Limits()
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    try:
        model = QwenControllerChatModel(
            plan_fn=lambda data: worker.call("plan", data, limits.call_timeout),
            request_fn=lambda messages: request,
            cache=False,
        ).bind_tools(tool_schemas())
        result = model.invoke([HumanMessage(content=request["original_question"])])
        print(json.dumps({
            "content": result.content,
            "tool_calls": result.tool_calls,
            "evidence_ids": result.additional_kwargs.get("evidence_ids", []),
            "usage": result.usage_metadata,
            "tool_executed": False,
        }, ensure_ascii=False, indent=2))
    finally:
        worker.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
