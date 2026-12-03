"""LangGraph + MCP Agent. 요청별 세션, 실행 예산 및 기존 V1 검증을 유지한다."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, redirect_stdout
from copy import deepcopy
import json
import math
import multiprocessing as mp
import sys
import time
from typing import TypedDict

from .mcp_controller import ABSTAIN, AGENT_TOOLS, ROOT, QwenPlanner, plan_action
from .mcp_registry import MCPToolRegistry
from .mcp_harness import MCPHarness, HarnessLimits, HarnessStopped, ActionRejected
from .mcp_session import open_tool_session

NLI_THRESHOLD = 0.0003734179772436619
APP_THRESHOLD = 0.29709747433662415


class BackendError(RuntimeError):
    pass


def validate_verification(result):
    if not isinstance(result, dict) or not isinstance(result.get("applicability"), dict):
        raise ValueError("Invalid verification result")
    app = result["applicability"]
    nli = result.get("grounding")
    scores = [nli, app.get("YES"), app.get("NO"), app.get("UNCERTAIN")]
    if not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in scores):
        raise ValueError("Invalid verification scores")
    passed = nli >= NLI_THRESHOLD and app["YES"] >= APP_THRESHOLD and app["YES"] > max(app["NO"], app["UNCERTAIN"])
    if result.get("passed") is not passed:
        raise ValueError("Inconsistent verification decision")
    return passed


def model_worker(connection):
    """검색 모델은 MCP 서버에서만 로드한다. Qwen/NLI는 이 프로세스에서 공유한다."""
    try:
        with redirect_stdout(sys.stderr):
            sys.path.insert(0, str(ROOT / "scripts"))
            import torch
            import yaml
            from load_base_model import load_model
            from inference_core import MODEL, REV, APPLICABILITY, label_scores, nli_scores, payload
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required")
            path = snapshot_download(MODEL, revision=REV, local_files_only=True)
            with (ROOT / "configs/rag/v3.yaml").open(encoding="utf-8-sig") as file:
                model, tokenizer, _ = load_model(yaml.safe_load(file))
            planner = QwenPlanner(model, tokenizer)
            nli_tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            nli_model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to("cuda").eval()
            if [nli_model.config.id2label[i].lower() for i in range(3)] != ["contradiction", "entailment", "neutral"]:
                raise ValueError("Unexpected NLI label order")
        connection.send(("ok", "ready"))
        while True:
            operation, data = connection.recv()
            if operation == "close":
                break
            try:
                with redirect_stdout(sys.stderr):
                    if operation == "plan":
                        registry = MCPToolRegistry(data["tools"])
                        try:
                            result = plan_action(data, registry, planner.choose, planner.generate)
                        except (ValueError, TypeError, KeyError):
                            connection.send(("invalid", None))
                            continue
                    elif operation == "verify":
                        question, docs, answer = data["question"], data["documents"], data["answer"]
                        app = label_scores(model, tokenizer, APPLICABILITY, payload(question, docs, answer))["probabilities"]
                        nli = nli_scores(nli_model, nli_tokenizer, question, docs, answer, batch=8)["grounding"]
                        result = {"grounding": nli, "applicability": app,
                                  "passed": bool(nli >= NLI_THRESHOLD and app["YES"] >= APP_THRESHOLD and app["YES"] > max(app["NO"], app["UNCERTAIN"]))}
                        validate_verification(result)
                    else:
                        raise ValueError("Unknown model operation")
                connection.send(("ok", result))
            except Exception as exc:
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send(("error", f"{type(exc).__name__}: {exc}"))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()


class ModelWorker:
    """한 번에 한 호출만 허용한다. timeout/cancel 시 모델 프로세스를 종료한다."""
    def __init__(self):
        self.connection = None
        self.process = None

    async def start(self, timeout=300):
        ctx = mp.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=model_worker, args=(child,))
        try:
            self.process.start()
            child.close()
            if await self._receive(timeout) != "ready":
                raise BackendError("Model worker not ready")
        except BaseException:
            child.close()
            self.close()
            raise

    async def _receive(self, timeout):
        deadline = time.monotonic() + timeout
        while True:
            if time.monotonic() >= deadline:
                self.close()
                raise TimeoutError("Model call deadline exceeded")
            if self.connection.poll():
                try:
                    status, result = self.connection.recv()
                except (EOFError, OSError) as exc:
                    self.close()
                    raise BackendError("Model worker exited") from exc
                if status == "invalid":
                    raise ValueError("Invalid model action")
                if status != "ok":
                    raise BackendError(str(result))
                return result
            if not self.process.is_alive():
                self.close()
                raise BackendError("Model worker exited")
            await asyncio.sleep(min(0.02, max(0, deadline - time.monotonic())))

    async def call(self, operation, data, timeout):
        if self.connection is None:
            raise BackendError("Model worker unavailable")
        try:
            self.connection.send((operation, data))
            return await self._receive(timeout)
        except asyncio.CancelledError:
            self.close()
            raise
        except (OSError, EOFError) as exc:
            self.close()
            raise BackendError("Model worker connection failed") from exc

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None and self.process.pid is not None:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(3)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(3)
            self.process.join(1)
        self.process = None


class GraphState(TypedDict, total=False):
    route: str
    result: dict


class RequestExecution:
    """세션을 소유한 task에서만 호출한다. 후보와 근거는 외부로 노출하지 않는다."""
    def __init__(self, harness, backend, on_progress=None):
        self.harness = harness
        self.backend = backend
        self.on_progress = on_progress
        self.started = time.monotonic()
        self.action = None
        self.verification_calls = 0

    def emit(self, event, **kwargs):
        if self.on_progress is not None:
            self.on_progress({"event": event, "step": self.harness.snapshot()["stats"]["controller_calls"], **kwargs})

    def finish(self, reason, answer=ABSTAIN, sources=None, verification=None):
        normal = reason in {"answered", "model_refused"}
        stats = self.harness.snapshot()["stats"]
        return {"route": "end", "result": {"answer": answer, "reason": reason,
                "normal_termination": normal, "sources": sources or [],
                "verification": verification, "stats": {**stats, "verification_calls": self.verification_calls},
                "seconds": time.monotonic() - self.started}}

    async def call(self, operation, data):
        result = await self.backend.call(operation, data, self.harness.call_timeout())
        self.harness.remaining_seconds()
        return result

    async def step(self, node):
        try:
            if node == "controller":
                request = self.harness.begin_step()
                self.emit("planning")
                try:
                    self.action = await self.call("plan", request)
                except ValueError:
                    self.harness.reject_plan()
                if isinstance(self.action, dict) and self.action.get("type") == "tool_call":
                    return {"route": "tool"}
                self.action = self.harness.final_candidate(self.action)
                return {"route": "refuse" if self.action["answer"] == ABSTAIN else "verify"}
            if node == "tool":
                name = self.action.get("name")
                event = {"search": "search", "read_document": "document_read"}.get(name)
                if event:
                    self.emit(event + "_started")
                result = await self.harness.dispatch(self.action)
                if event == "search":
                    self.emit("search_completed", count=len(result["results"]))
                elif event == "document_read":
                    self.emit("document_read_completed", evidence_id=result["evidence_id"])
                self.action = None
                return {"route": "controller"}
            if node == "refuse":
                self.harness.remaining_seconds()
                return self.finish("model_refused")
            if node == "verify":
                answer, ids = self.action["answer"], self.action["evidence_ids"]
                state = self.harness.snapshot()
                documents = [deepcopy(state["evidence"][i]) for i in ids]
                self.emit("verification_started")
                self.verification_calls += 1
                result = await self.call("verify", {"question": self.harness.request()["question"],
                                                    "answer": answer, "documents": documents})
                passed = validate_verification(result)
                self.emit("verification_completed", passed=passed)
                if passed:
                    sources = [{"evidence_id": i, **doc} for i, doc in zip(ids, documents)]
                    return self.finish("answered", answer, sources, result)
                self.harness.reject_verification()
                self.action = None
                return {"route": "controller"}
            raise ValueError("Unknown graph node")
        except ActionRejected:
            self.action = None
            return {"route": "controller"}
        except HarnessStopped as exc:
            return self.finish(exc.reason)
        except TimeoutError:
            return self.finish("timeout")
        except (BackendError, ValueError, TypeError, KeyError):
            return self.finish("backend_error")


def build_graph(relay):
    """그래프는 분기만 담당한다. 세션/하네스 접근은 소유 task로 위임한다."""
    from langgraph.graph import StateGraph, START, END
    graph = StateGraph(GraphState)
    routes = {"controller": "controller", "tool": "tool", "verify": "verify", "refuse": "refuse", "end": END}
    def make_node(name):
        async def node(state):
            return await relay(name)
        return node
    for name in ("controller", "tool", "verify", "refuse"):
        graph.add_node(name, make_node(name))
        graph.add_conditional_edges(name, lambda state: state["route"], routes)
    graph.add_edge(START, "controller")
    return graph.compile()


async def run_agent(question, backend, *, limits=None, on_progress=None, session_factory=open_tool_session):
    """모델 backend는 호출자가 관리한다. 매 질문마다 새 MCP 연결을 사용한다."""
    from langgraph.errors import GraphRecursionError
    limits = HarnessLimits() if limits is None else limits
    async with session_factory(allowed_tools=AGENT_TOOLS, call_timeout=limits.call_timeout) as session:
        execution = RequestExecution(MCPHarness(question, session, limits=limits), backend, on_progress)
        queue = asyncio.Queue()

        async def relay(name):
            future = asyncio.get_running_loop().create_future()
            await queue.put((name, future))
            return await future

        graph = build_graph(relay)
        task = asyncio.create_task(graph.ainvoke({"route": "controller"}, config={"recursion_limit": 2 * limits.max_steps + 8}))
        task.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                name, future = item
                if future.cancelled():
                    continue
                update = await execution.step(name)
                if not future.done():
                    future.set_result(update)
            try:
                state = await task
            except GraphRecursionError:
                state = execution.finish("step_limit")
            if state.get("route") != "end" or not isinstance(state.get("result"), dict):
                raise RuntimeError("Graph did not terminate")
            return {"question": question.strip(), **state["result"]}
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


QUESTION = "Does StoredIQ support TLS 1.2?"
TEXT = "StoredIQ supports TLS 1.2."
SEARCH = {"type": "tool_call", "name": "search", "arguments": {"query": QUESTION, "strategy": "hybrid", "top_k": 1}}
REFUSE = {"type": "final", "answer": ABSTAIN, "evidence_ids": []}
PASS = {"passed": True, "grounding": 1.0, "applicability": {"YES": 0.9, "NO": 0.05, "UNCERTAIN": 0.05}}
FAIL = {**PASS, "passed": False, "grounding": 0.0}


class ScriptedBackend:
    """실제 Tool 결과에서 ID를 선택하는 테스트용 Controller. GPU 모델을 대체한다."""
    def __init__(self, scores=(PASS,), actions=("search", "read", "final")):
        self.actions = iter(actions)
        self.scores = iter(scores)
        self.calls = []

    async def call(self, operation, data, timeout):
        assert 0 < timeout <= 90
        self.calls.append(operation)
        if operation == "verify":
            assert data["documents"] and data["documents"][0]["text"]
            return deepcopy(next(self.scores))
        action = next(self.actions)
        if action == "search":
            return deepcopy(SEARCH)
        if action == "read":
            return {"type": "tool_call", "name": "read_document", "arguments": {"chunk_id": next(iter(data["found"])), "offset": 0, "max_chars": 6000}}
        if action == "final":
            return {"type": "final", "answer": TEXT, "evidence_ids": [next(iter(data["evidence"]))]}
        if action == "timeout":
            raise TimeoutError("fixture")
        return deepcopy(REFUSE)


@asynccontextmanager
async def fake_session(**kwargs):
    owner = asyncio.current_task()
    class Session:
        tool_names = ("search", "read_document")
        def tool_schemas(self):
            return [{"name": name, "inputSchema": {"type": "object"}} for name in self.tool_names]
        async def call_tool(self, name, arguments, *, timeout=None):
            assert asyncio.current_task() is owner
            if name == "search":
                return {"ok": True, "results": [{"chunk_id": "c1", "filename": "test.txt", "preview": TEXT, "characters": len(TEXT)}]}
            return {"ok": True, "evidence_id": "e1", "chunk_id": "c1", "filename": "test.txt", "text": TEXT, "start": 0, "end": len(TEXT), "next_offset": None}
    yield Session()


async def fixture_test():
    events = []
    backend = ScriptedBackend()
    result = await run_agent(QUESTION, backend, session_factory=fake_session, on_progress=events.append)
    assert result["reason"] == "answered" and result["sources"][0]["chunk_id"] == "c1"
    assert backend.calls == ["plan", "plan", "plan", "verify"] and events[-1]["passed"] is True
    assert result["stats"]["tool_executions"] == 2
    print("StateGraph / MCP Owner Task / Search / Read / Verify: PASS")
    result = await run_agent(QUESTION, ScriptedBackend((FAIL, PASS), ("search", "read", "final", "final")), session_factory=fake_session)
    assert result["reason"] == "answered" and result["stats"]["verification_rejections"] == 1
    result = await run_agent(QUESTION, ScriptedBackend((FAIL,), ("search", "read", "final", "refuse")), session_factory=fake_session)
    assert result["reason"] == "model_refused" and not result["sources"]
    result = await run_agent(QUESTION, ScriptedBackend(actions=("search", "search", "refuse")), session_factory=fake_session)
    assert result["reason"] == "model_refused" and result["stats"]["repeated_calls"] == 1
    print("Verification Retry / Refusal / Duplicate: PASS")
    for backend, limits, reason in [(ScriptedBackend(actions=("search",)), HarnessLimits(max_steps=1), "step_limit"),
                                     (ScriptedBackend(actions=("timeout",)), HarnessLimits(), "timeout"),
                                     (ScriptedBackend(({**PASS, "grounding": float("nan")},)), HarnessLimits(), "backend_error")]:
        result = await run_agent(QUESTION, backend, limits=limits, session_factory=fake_session)
        assert result["reason"] == reason and not result["sources"] and result["answer"] == ABSTAIN
    print("Step Limit / Timeout / Invalid Verification / Isolation: PASS")
    print("MCP LangGraph Fixture Test: OK")


async def read_test():
    result = await run_agent(QUESTION, ScriptedBackend())
    assert result["reason"] == "answered" and result["sources"]
    print("MCP LangGraph Live Tool Test: OK (scripted controller/verifier)")
    print("Source:", result["sources"][0]["filename"])


async def real_test(question):
    worker = ModelWorker()
    try:
        await worker.start()
        result = await run_agent(question, worker)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["normal_termination"] else 1
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture-test", action="store_true")
    mode.add_argument("--read-test", action="store_true")
    mode.add_argument("--question")
    args = parser.parse_args()
    if args.fixture_test:
        asyncio.run(fixture_test())
    elif args.read_test:
        asyncio.run(read_test())
    else:
        return asyncio.run(real_test(args.question))
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
