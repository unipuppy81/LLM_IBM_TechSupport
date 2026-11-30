"""Stage 6-4: bounded FIFO serving, SSE, explicit failures and worker recovery.

Run one Uvicorn worker, without --reload. Place next to agent_tool_calling.py.
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
from collections import deque
from dataclasses import replace
from functools import partial
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StrictStr
from starlette.concurrency import run_in_threadpool

from agent.agent_tool_calling import ABSTAIN, Harness, Limits, ModelProcess, find_project

from agent.monitoring import monitor_from_env

logger = logging.getLogger(__name__)
MAX_WAITING = 8
QUEUE_TIMEOUT = 120.0
RECOVERY_POLL = 0.25


class AskRequest(BaseModel):
    question: StrictStr = Field(min_length=1, max_length=6000)


@dataclass
class RequestJob:
    request_id: str
    question: str
    submitted_at: float
    future: asyncio.Future
    events: asyncio.Queue | None = None
    deadline: float = 0.0
    timer: asyncio.TimerHandle | None = None


def build_worker(limits: Limits):
    return ModelProcess(find_project(None), False, limits.startup_timeout)


def worker_ready(worker):
    return worker is not None and worker.alive and worker.process.is_alive()


def failure(reason):
    return {"answer": None, "reason": reason, "normal_termination": False}


def execute_request(worker, harness_factory, limits, question, request_id, on_progress=None):
    """Only the queue consumer calls this; the Pipe is never shared concurrently."""
    try:
        if not worker_ready(worker):
            return 503, failure("worker_unavailable")
        harness = harness_factory(worker, limits)
        result = (harness.run(question, on_progress=on_progress) if on_progress is not None
                  else harness.run(question))
        reason = result["reason"]
        if reason == "timeout":
            worker.close()
            return 504, {**failure("timeout"), "stats": result["stats"]}
        if reason == "backend_error" or not worker_ready(worker):
            return 503, {**failure("worker_unavailable"), "stats": result["stats"]}
        if reason not in {"answered", "model_refused"} or not result["normal_termination"]:
            return 502, {**failure(reason), "stats": result["stats"]}
        sources = [{k: row[k] for k in ("evidence_id", "chunk_id", "filename") if k in row}
                   for row in result["sources"]] if reason == "answered" else []
        return 200, {
            "answer": result["answer"] if reason == "answered" else ABSTAIN,
            "reason": reason, "normal_termination": True,
            "sources": sources, "stats": result["stats"],
        }
    except TimeoutError:
        if worker is not None:
            worker.close()
        return 504, failure("timeout")
    except Exception:
        logger.exception("Agent request failed: %s", request_id)
        if not worker_ready(worker):
            return 503, failure("worker_unavailable")
        return 500, failure("internal_error")


def create_app(worker_factory=build_worker, harness_factory=Harness, limits=None,
               max_waiting=MAX_WAITING, queue_timeout=QUEUE_TIMEOUT, optimize_reads=False, monitor=None):
    limits = limits if limits is not None else Limits()
    limits.validate()
    if optimize_reads:
        harness_factory = partial(harness_factory, optimize_reads=True)
    if type(max_waiting) is not int or max_waiting < 1:
        raise ValueError("max_waiting must be a positive integer")
    if not math.isfinite(queue_timeout) or queue_timeout <= 0:
        raise ValueError("queue_timeout must be positive and finite")

    def response(code, payload, request_id, submitted_at, queue_seconds=0.0,
                 execution_seconds=0.0):
        elapsed = time.monotonic() - submitted_at
        if monitor is not None:
            monitor.request(request_id=request_id, status=code, reason=payload["reason"],
                            normal=payload["normal_termination"], queue=queue_seconds,
                            execution=execution_seconds, elapsed=elapsed)
        return JSONResponse(status_code=code, content={
            "request_id": request_id, **payload,
            "queue_seconds": queue_seconds,
            "execution_seconds": execution_seconds,
            "seconds": elapsed,
        })

    def complete(job, code, payload, queue_seconds=0.0, execution_seconds=0.0):
        # All completion and queue operations are confined to the ASGI event loop.
        if job.future.done():
            return
        if job.timer is not None:
            job.timer.cancel()
        result = response(code, payload, job.request_id, job.submitted_at,
                          queue_seconds, execution_seconds)
        job.future.set_result(result)
        if job.events is not None:
            job.events.put_nowait({"event": "final" if code == 200 else "error",
                                   "http_status": code, **json.loads(result.body)})

    def expire(app, job):
        # Remove expired waiting jobs immediately, freeing capacity even while
        # another request or model startup is running in the threadpool.
        try:
            app.state.queue.remove(job)
        except ValueError:
            return  # already dispatched or completed
        complete(job, 504, failure("queue_timeout"), time.monotonic() - job.submitted_at)

    def fail_waiting(app, reason):
        while app.state.queue:
            job = app.state.queue.popleft()
            complete(job, 503, failure(reason), time.monotonic() - job.submitted_at)

    async def recover(app):
        """Single consumer owns replacement; no automatic replay of failed jobs."""
        state = app.state
        if state.recovery_failed or not state.accepting:
            fail_waiting(app, "worker_unavailable")
            return
        state.recovering = True
        state.restart_attempts += 1
        if monitor is not None:
            monitor.event("worker_recovery_started", attempt=state.restart_attempts)
        started = time.monotonic()
        old = state.worker
        try:
            if old is not None:
                await run_in_threadpool(old.close)
                # Never create another CUDA process while the old one survives.
                if old.process.is_alive():
                    raise RuntimeError("Old worker did not stop")
            state.worker = None
            new = await run_in_threadpool(worker_factory, limits)
            state.worker = new
            if not worker_ready(new):
                raise RuntimeError("Replacement worker did not start")
            state.worker_generation += 1
            state.restart_successes += 1
        except Exception:
            logger.exception("Model worker recovery failed")
            state.recovery_failed = True  # fail closed; operator restarts server
            fail_waiting(app, "worker_unavailable")
        finally:
            state.last_recovery_seconds = time.monotonic() - started
            state.recovering = False
            if monitor is not None:
                monitor.event("worker_recovery_completed", success=not state.recovery_failed,
                              generation=state.worker_generation, seconds=state.last_recovery_seconds)

    async def consume(app):
        state = app.state
        while True:
            if not state.accepting and not state.queue:
                return
            if not worker_ready(state.worker):
                if state.accepting and not state.recovery_failed:
                    await recover(app)
                else:
                    fail_waiting(app, "worker_unavailable")
            if not state.queue:
                if not state.accepting:
                    return
                state.wake.clear()
                try:
                    await asyncio.wait_for(state.wake.wait(), timeout=RECOVERY_POLL)
                except asyncio.TimeoutError:
                    pass  # detect unexpected idle worker exit
                continue
            job = state.queue.popleft()
            if job.timer is not None:
                job.timer.cancel()
            dispatched_at = time.monotonic()
            queue_seconds = dispatched_at - job.submitted_at
            if dispatched_at >= job.deadline:
                complete(job, 504, failure("queue_timeout"), queue_seconds)
                continue
            if not worker_ready(state.worker):
                complete(job, 503, failure("worker_unavailable"), queue_seconds)
                continue
            state.active_request_id = job.request_id
            loop = asyncio.get_running_loop()
            def publish(progress, current_job=job):
                loop.call_soon_threadsafe(current_job.events.put_nowait, progress)
            if job.events is not None:
                job.events.put_nowait({"event": "started", "queue_seconds": queue_seconds})
            try:
                try:
                    code, payload = await run_in_threadpool(
                        execute_request, state.worker, harness_factory, limits,
                        job.question, job.request_id, publish if job.events is not None else None,
                    )
                except Exception:
                    logger.exception("Queue execution failed: %s", job.request_id)
                    code, payload = 500, failure("internal_error")
                # Preserve the failed request's status. Recovery serves later jobs only.
                needs_recovery = (payload["reason"] in {"timeout", "worker_unavailable"}
                                  or not worker_ready(state.worker))
                if needs_recovery:
                    state.recovering = True
                complete(job, code, payload, queue_seconds, time.monotonic() - dispatched_at)
            finally:
                state.active_request_id = None
            if needs_recovery:
                try:
                    await recover(app)
                finally:
                    state.recovering = False

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.worker = None
        state.queue = deque()
        state.wake = asyncio.Event()
        state.active_request_id = None
        state.accepting = False
        state.recovering = False
        state.recovery_failed = False
        state.worker_generation = 0
        state.restart_attempts = 0
        state.restart_successes = 0
        state.last_recovery_seconds = None
        started = time.monotonic()
        consumer = None
        gpu_task = None
        if monitor is not None:
            monitor.start()
        try:
            state.worker = await run_in_threadpool(worker_factory, limits)
            state.startup_seconds = time.monotonic() - started
            if not worker_ready(state.worker):
                raise RuntimeError("Model worker did not start")
            state.worker_generation = 1
            state.accepting = True
            consumer = asyncio.create_task(consume(app))
            if monitor is not None:
                monitor.event("server_ready", startup_seconds=state.startup_seconds)
                gpu_task = asyncio.create_task(monitor.poll_gpu())
            yield
        finally:
            state.accepting = False
            state.wake.set()
            try:
                if gpu_task is not None:
                    gpu_task.cancel()
                    await asyncio.gather(gpu_task, return_exceptions=True)
                if consumer is not None:
                    await consumer
                if state.worker is not None:
                    await run_in_threadpool(state.worker.close)
                state.worker = None
            finally:
                if monitor is not None:
                    monitor.event("server_stopped" if consumer is not None else "startup_failed")
                    monitor.close()

    app = FastAPI(title="IBM TechSupport Agent", version="0.5.0", lifespan=lifespan)

    @app.get("/health")
    async def health():
        state = app.state
        worker = getattr(state, "worker", None)
        alive = worker_ready(worker)
        recovering = getattr(state, "recovering", False)
        failed = getattr(state, "recovery_failed", False)
        ready = alive and getattr(state, "accepting", False) and not recovering and not failed
        return JSONResponse(status_code=200 if ready else 503, content={
            "status": "ready" if ready else "recovering" if recovering else "unavailable",
            "worker_alive": alive,
            "busy": getattr(state, "active_request_id", None) is not None,
            "startup_seconds": getattr(state, "startup_seconds", None),
            "queue_depth": len(getattr(state, "queue", ())),
            "queue_capacity": max_waiting,
            "optimize_reads": optimize_reads,
            "queue_timeout_seconds": queue_timeout,
            "worker_generation": getattr(state, "worker_generation", 0),
            "worker_pid": getattr(getattr(worker, "process", None), "pid", None) if alive else None,
            "restart_attempts": getattr(state, "restart_attempts", 0),
            "restart_successes": getattr(state, "restart_successes", 0),
            "last_recovery_seconds": getattr(state, "last_recovery_seconds", None),
            "recovery_failed": failed,
        })

    if monitor is not None:
        @app.get("/metrics")
        async def metrics():
            health_response = await health()
            return {**monitor.snapshot(), "worker": json.loads(health_response.body)}

        @app.exception_handler(RequestValidationError)
        async def validation_error(request: Request, exc: RequestValidationError):
            if request.method == "POST" and request.url.path in {"/ask", "/ask/stream"}:
                monitor.validation += 1
                monitor.request(request_id=uuid4().hex, status=422, reason="validation_error",
                                normal=False, queue=None, execution=None, elapsed=None)
            return await request_validation_exception_handler(request, exc)

    def admit(body: AskRequest, streaming=False):
        state = app.state
        request_id = uuid4().hex
        submitted_at = time.monotonic()
        question = body.question.strip()
        if not question:
            return response(422, failure("empty_question"), request_id, submitted_at)
        if getattr(state, "recovering", False):
            return response(503, failure("worker_recovering"), request_id, submitted_at)
        if (not getattr(state, "accepting", False) or state.recovery_failed
                or not worker_ready(state.worker)):
            return response(503, failure("worker_unavailable"), request_id, submitted_at)
        if len(state.queue) >= max_waiting:
            return response(503, failure("queue_full"), request_id, submitted_at)
        loop = asyncio.get_running_loop()
        job = RequestJob(request_id, question, submitted_at, loop.create_future(),
                         asyncio.Queue() if streaming else None,
                         deadline=submitted_at + queue_timeout)
        state.queue.append(job)
        job.timer = loop.call_later(queue_timeout, expire, app, job)
        if job.events is not None:
            job.events.put_nowait({"event": "queued", "queue_depth": len(state.queue)})
        state.wake.set()
        return job

    @app.post("/ask")
    async def ask(body: AskRequest):
        job = admit(body)
        if isinstance(job, JSONResponse):
            return job
        # Accepted jobs finish even if the HTTP client stops waiting.
        return await asyncio.shield(job.future)

    @app.post("/ask/stream")
    async def ask_stream(body: AskRequest):
        job = admit(body, streaming=True)
        if isinstance(job, JSONResponse):
            return job

        async def generate():
            seq = 0
            while True:
                try:
                    item = await asyncio.wait_for(job.events.get(), timeout=10.0)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                kind = item["event"]
                seq += 1
                data = {"request_id": job.request_id, "seq": seq,
                        **{k: v for k, v in item.items() if k != "event"}}
                yield f"event: {kind}\nid: {seq}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                if kind in {"final", "error"}:
                    return

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


# Explicit environment overrides are useful for local fault-injection tests.
# Defaults retain the Stage 6-3 inference policy and one model worker.
def app_from_env():
    defaults = Limits()
    limits = replace(defaults,
        call_timeout=float(os.getenv("AGENT_CALL_TIMEOUT", defaults.call_timeout)),
        question_timeout=float(os.getenv("AGENT_QUESTION_TIMEOUT", defaults.question_timeout)),
        startup_timeout=float(os.getenv("AGENT_STARTUP_TIMEOUT", defaults.startup_timeout)))
    optimize = os.getenv("AGENT_OPTIMIZE_READS", "0")
    if optimize not in {"0", "1"}:
        raise ValueError("AGENT_OPTIMIZE_READS must be 0 or 1")
    return create_app(limits=limits, optimize_reads=optimize == "1",
        max_waiting=int(os.getenv("AGENT_MAX_WAITING", MAX_WAITING)),
        queue_timeout=float(os.getenv("AGENT_QUEUE_TIMEOUT", QUEUE_TIMEOUT)),
        monitor=monitor_from_env())


app = app_from_env()
