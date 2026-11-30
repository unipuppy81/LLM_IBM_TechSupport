"""Stage 6-1: FastAPI serving for the existing Tool Calling Harness.

Place next to agent_tool_calling.py in IBMTechSupport/scripts/agent/.
Run one Uvicorn worker, without --reload. Bind to localhost for development.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictStr
from starlette.concurrency import run_in_threadpool

from agent.agent_tool_calling import ABSTAIN, Harness, Limits, ModelProcess, find_project

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: StrictStr = Field(min_length=1, max_length=6000)


def build_worker(limits: Limits):
    # Uses the same local model cache and configuration as the Stage 5 CLI.
    return ModelProcess(find_project(None), False, limits.startup_timeout)


def worker_ready(worker):
    return worker is not None and worker.alive and worker.process.is_alive()


def create_app(worker_factory=build_worker, harness_factory=Harness, limits=None):
    limits = limits if limits is not None else Limits()
    limits.validate()
    # One request can own the existing duplex multiprocessing Pipe at a time.
    # No waiting queue in Stage 6-1: reject concurrent inference requests.
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.worker = None
        started = time.monotonic()
        worker = await run_in_threadpool(worker_factory, limits)
        app.state.worker = worker
        app.state.startup_seconds = time.monotonic() - started
        try:
            if not worker_ready(worker):
                raise RuntimeError("Model worker did not start")
            yield
        finally:
            # Uvicorn waits for active requests before lifespan shutdown.
            await run_in_threadpool(worker.close)
            app.state.worker = None

    app = FastAPI(title="IBM TechSupport Agent", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        ready = worker_ready(getattr(app.state, "worker", None))
        return JSONResponse(status_code=200 if ready else 503, content={
            "status": "ready" if ready else "unavailable",
            "worker_alive": ready,
            "busy": lock.locked(),
            "startup_seconds": getattr(app.state, "startup_seconds", None),
        })

    def error_response(code, reason, request_id, started):
        return JSONResponse(status_code=code, content={
            "request_id": request_id,
            "answer": None,
            "reason": reason,
            "normal_termination": False,
            "seconds": time.monotonic() - started,
        })

    @app.post("/ask")
    def ask(body: AskRequest):
        # A synchronous endpoint runs in Starlette's thread pool, not the ASGI
        # event loop. Its lock stays held even if the client disconnects.
        request_id = uuid4().hex
        started = time.monotonic()
        question = body.question.strip()
        if not question:
            return error_response(422, "empty_question", request_id, started)
        if not lock.acquire(blocking=False):
            return error_response(503, "worker_busy", request_id, started)
        try:
            worker = getattr(app.state, "worker", None)
            if not worker_ready(worker):
                return error_response(503, "worker_unavailable", request_id, started)
            # Fresh request-local Harness state, persistent model process.
            result = harness_factory(worker, limits).run(question)
            reason = result["reason"]
            if reason == "timeout":
                # Harness can also report a deadline before calling the worker.
                # In either case retire the worker; no automatic restart yet.
                worker.close()
                return error_response(504, "timeout", request_id, started)
            if reason == "backend_error" or not worker_ready(worker):
                return error_response(503, "worker_unavailable", request_id, started)
            if reason not in {"answered", "model_refused"} or not result["normal_termination"]:
                return error_response(502, reason, request_id, started)
            # Only the Harness-approved final answer is returned. No raw
            # controller candidates, document bodies or rejected answers.
            sources = [{k: row[k] for k in ("evidence_id", "chunk_id", "filename") if k in row}
                       for row in result["sources"]] if reason == "answered" else []
            return {
                "request_id": request_id,
                "answer": result["answer"] if reason == "answered" else ABSTAIN,
                "reason": reason,
                "normal_termination": True,
                "sources": sources,
                "stats": result["stats"],
                "seconds": time.monotonic() - started,
            }
        except TimeoutError:
            if worker is not None:
                worker.close()
            return error_response(504, "timeout", request_id, started)
        except Exception:
            logger.exception("Agent request failed: %s", request_id)
            return error_response(500, "internal_error", request_id, started)
        finally:
            lock.release()

    return app


app = create_app()
