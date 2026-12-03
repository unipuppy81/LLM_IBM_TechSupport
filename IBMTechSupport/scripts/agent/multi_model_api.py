"""Step 9-4: version-aware FastAPI, single bounded FIFO, SSE and monitoring.
Install in IBMTechSupport/scripts/agent; use one Uvicorn worker, no reload.
The original serve_agent.py remains unchanged. GPU workers are lazy-loaded by
ModelRouter. HTTP readiness means the router accepts requests, not GPU warmup.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, StrictStr
from starlette.concurrency import run_in_threadpool

if __package__:
    from .model_router import ModelRouter, REGISTRY, DEFAULT_VERSION, ABSTAIN
else:
    from model_router import ModelRouter, REGISTRY, DEFAULT_VERSION, ABSTAIN

LOG = logging.getLogger(__name__)
MAX_WAITING = 8
QUEUE_TIMEOUT = 120.0


class AskRequest(BaseModel):
    question: StrictStr = Field(min_length=1, max_length=6000)
    version: Literal['v1', 'v2', 'v2-lang', 'v1-lang'] = DEFAULT_VERSION


@dataclass(eq=False)
class Job:
    request_id: str
    question: str
    version: str
    submitted: float
    deadline: float
    future: asyncio.Future
    events: asyncio.Queue | None = None
    timer: asyncio.TimerHandle | None = None


def failure(reason):
    return dict(answer=None, reason=reason, normal_termination=False, sources=[], stats={})


def execute(router, job, progress=None):
    """Never expose candidate answers or silently fall back to another version."""
    try:
        result = router.run(job.question, version=job.version, on_progress=progress)
        if result['version'] != job.version:
            raise ValueError('Router returned wrong version')
        reason = result['reason']
        if reason == 'timeout':
            status = 504
        elif reason == 'backend_error':
            status = 503
            reason = 'worker_unavailable'
        elif reason in ('answered', 'model_refused') and result['normal_termination'] is True:
            answer = result['answer']
            if (not isinstance(answer, str) or not answer.strip()
                    or (answer == ABSTAIN) != (reason == 'model_refused')):
                raise ValueError('Inconsistent final answer')
            sources = [{k: d[k] for k in ('evidence_id', 'chunk_id', 'filename') if k in d}
                       for d in result.get('sources', [])] if reason == 'answered' else []
            return 200, dict(answer=answer, reason=reason, normal_termination=True,
                             sources=sources, stats=result.get('stats', {}))
        else:
            status = 502
        return status, {**failure(reason), 'stats': result.get('stats', {})}
    except TimeoutError:
        return 504, failure('timeout')
    except Exception:
        LOG.exception('Request failed: %s', job.request_id)
        return 500, failure('internal_error')


def create_app(router_factory=ModelRouter, max_waiting=MAX_WAITING,
               queue_timeout=QUEUE_TIMEOUT, monitor=None):
    if type(max_waiting) is not int or max_waiting < 1:
        raise ValueError('max_waiting must be a positive integer')
    if not math.isfinite(queue_timeout) or queue_timeout <= 0:
        raise ValueError('queue_timeout must be positive and finite')

    def report(method, *args, **kwargs):
        if monitor is not None:
            try:
                getattr(monitor, method)(*args, **kwargs)
            except Exception:
                # Monitoring failure must not strand an accepted request.
                LOG.exception('Monitoring operation failed: %s', method)

    def response(code, payload, request_id, version, submitted, queue=0., execution=0.):
        elapsed = time.monotonic() - submitted
        report('request', request_id=request_id, status=code, reason=payload['reason'],
               normal=payload['normal_termination'], queue=queue, execution=execution, elapsed=elapsed)
        report('event', 'versioned_request', request_id=request_id, version=version, status=code)
        return JSONResponse(status_code=code, content=dict(request_id=request_id,
                            version=version, **payload, queue_seconds=queue,
                            execution_seconds=execution, seconds=elapsed))

    def complete(job, code, payload, queue=0., execution=0.):
        if job.future.done():
            return
        if job.timer is not None:
            job.timer.cancel()
        try:
            result = response(code, payload, job.request_id, job.version, job.submitted, queue, execution)
        except Exception:
            LOG.exception('Result serialization failed: %s', job.request_id)
            code = 500
            result = JSONResponse(status_code=code, content=dict(request_id=job.request_id,
                version=job.version, **failure('internal_error'), queue_seconds=queue,
                execution_seconds=execution, seconds=time.monotonic()-job.submitted))
        job.future.set_result(result)
        if job.events is not None:
            job.events.put_nowait(dict(event='final' if code == 200 else 'error',
                                      http_status=code, **json.loads(result.body)))

    def expire(state, job):
        try:
            state.queue.remove(job)
        except ValueError:
            return
        complete(job, 504, failure('queue_timeout'), time.monotonic()-job.submitted)

    async def consume(state):
        # Only this consumer enters ModelRouter. Each request keeps its own version.
        while state.accepting or state.queue:
            if not state.queue:
                state.wake.clear()
                await state.wake.wait()
                continue
            job = state.queue.popleft()
            if job.timer is not None:
                job.timer.cancel()
            started = time.monotonic()
            queued = started - job.submitted
            if started >= job.deadline:
                complete(job, 504, failure('queue_timeout'), queued)
                continue
            state.active_request_id = job.request_id
            state.requested_version = job.version
            loop = asyncio.get_running_loop()

            def publish(item, current=job):
                # Agent 진행 메타데이터만 전달하며 후보 답변은 노출하지 않는다.
                if current.events is not None and isinstance(item, dict):
                    loop.call_soon_threadsafe(current.events.put_nowait, item)

            if job.events is not None:
                job.events.put_nowait(dict(event='started', queue_seconds=queued))
            try:
                code, payload = await run_in_threadpool(execute, state.router, job,
                                                       publish if job.events is not None else None)
                if code in (503, 504):
                    state.worker_failures += 1
                complete(job, code, payload, queued, time.monotonic()-started)
            except Exception:
                LOG.exception('Queue consumer failed request: %s', job.request_id)
                complete(job, 500, failure('internal_error'), queued, time.monotonic()-started)
            finally:
                state.active_request_id = None
                state.requested_version = None

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.accepting = False
        state.router = None
        state.queue = deque()
        state.wake = asyncio.Event()
        state.active_request_id = None
        state.requested_version = None
        state.worker_failures = 0
        consumer = gpu_task = None
        monitor_started = False
        started = time.monotonic()
        try:
            if monitor is not None:
                monitor.start()
                monitor_started = True
            state.router = await run_in_threadpool(router_factory)
            state.startup_seconds = time.monotonic() - started
            state.accepting = True
            consumer = asyncio.create_task(consume(state))
            report('event', 'server_ready', startup_seconds=state.startup_seconds,
                   default_version=DEFAULT_VERSION, lazy_loading=True)
            if monitor is not None:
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
            finally:
                try:
                    if state.router is not None:
                        await run_in_threadpool(state.router.close)
                finally:
                    state.router = None
                    if monitor_started:
                        report('event', 'server_stopped' if consumer is not None else 'startup_failed')
                        monitor.close()

    app = FastAPI(title='IBM TechSupport Versioned Agent', version='0.6.0', lifespan=lifespan)

    @app.get('/models')
    async def models():
        return dict(default=DEFAULT_VERSION, models=dict(REGISTRY))

    @app.get('/health')
    async def health():
        state = app.state
        router = getattr(state, 'router', None)
        accepting = getattr(state, 'accepting', False) and router is not None
        active = getattr(router, 'active_version', None)
        # Read-only snapshot, no router lock or GPU initialization in health checks.
        worker = getattr(router, '_worker', None)
        alive = False
        try:
            alive = worker is not None and worker.is_alive()
        except (OSError, ValueError, AssertionError):
            pass  # a simultaneous version switch may have just closed the worker
        return JSONResponse(status_code=200 if accepting else 503, content=dict(
            status='ready' if accepting else 'unavailable', router_ready=accepting,
            default_version=DEFAULT_VERSION, active_version=active if alive else None,
            worker_alive=alive, lazy_loading=True, requested_version=getattr(state, 'requested_version', None),
            busy=getattr(state, 'active_request_id', None) is not None,
            startup_seconds=getattr(state, 'startup_seconds', None), queue_depth=len(getattr(state, 'queue', ())),
            queue_capacity=max_waiting, queue_timeout_seconds=queue_timeout,
            worker_failures=getattr(state, 'worker_failures', 0), optimize_reads=False))

    if monitor is not None:
        @app.get('/metrics')
        async def metrics():
            return {**monitor.snapshot(), 'worker': json.loads((await health()).body)}

        @app.exception_handler(RequestValidationError)
        async def validation_error(request: Request, exc: RequestValidationError):
            if request.method == 'POST' and request.url.path in ('/ask', '/ask/stream'):
                monitor.validation += 1
                report('request', request_id=uuid4().hex, status=422, reason='validation_error',
                       normal=False, queue=None, execution=None, elapsed=None)
            return await request_validation_exception_handler(request, exc)

    def admit(body, stream=False):
        state = app.state
        request_id, submitted = uuid4().hex, time.monotonic()
        question = body.question.strip()
        if not question:
            return response(422, failure('empty_question'), request_id, body.version, submitted)
        if not getattr(state, 'accepting', False):
            return response(503, failure('worker_unavailable'), request_id, body.version, submitted)
        if len(state.queue) >= max_waiting:
            return response(503, failure('queue_full'), request_id, body.version, submitted)
        loop = asyncio.get_running_loop()
        job = Job(request_id, question, body.version, submitted, submitted+queue_timeout,
                  loop.create_future(), asyncio.Queue() if stream else None)
        state.queue.append(job)
        job.timer = loop.call_later(queue_timeout, expire, state, job)
        if job.events is not None:
            job.events.put_nowait(dict(event='queued', queue_depth=len(state.queue)))
        state.wake.set()
        return job

    @app.post('/ask')
    async def ask(body: AskRequest):
        job = admit(body)
        if isinstance(job, JSONResponse):
            return job
        return await asyncio.shield(job.future)

    @app.post('/ask/stream')
    async def stream(body: AskRequest):
        job = admit(body, True)
        if isinstance(job, JSONResponse):
            return job

        async def events():
            seq = 0
            while True:
                try:
                    item = await asyncio.wait_for(job.events.get(), timeout=10.)
                except asyncio.TimeoutError:
                    yield ': heartbeat\n\n'
                    continue
                kind = item['event']
                seq += 1
                data = {k: v for k, v in item.items() if k != 'event'}
                data.update(request_id=job.request_id, version=job.version, seq=seq)
                yield f'event: {kind}\nid: {seq}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'
                if kind in ('final', 'error'):
                    return

        return StreamingResponse(events(), media_type='text/event-stream',
                                 headers={'Cache-Control':'no-cache', 'X-Accel-Buffering':'no'})

    return app


def app_from_env():
    from agent.monitoring import monitor_from_env
    # 9-3 Router currently owns fixed model deadlines. Reject non-default overrides
    # rather than claiming an environment override changed actual worker behavior.
    for key, default in [('AGENT_CALL_TIMEOUT',90.), ('AGENT_QUESTION_TIMEOUT',300.),
                         ('AGENT_STARTUP_TIMEOUT',300.)]:
        if float(os.getenv(key, str(default))) != default:
            raise ValueError(f'{key}: versioned router currently uses fixed deadline {default}')
    if os.getenv('AGENT_OPTIMIZE_READS','0') != '0':
        raise ValueError('Versioned router preserves optimize_reads=0')
    return create_app(max_waiting=int(os.getenv('AGENT_MAX_WAITING',str(MAX_WAITING))),
                      queue_timeout=float(os.getenv('AGENT_QUEUE_TIMEOUT',str(QUEUE_TIMEOUT))),
                      monitor=monitor_from_env())


def self_test():
    import threading
    import unittest
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient

    class FakeRouter:
        def __init__(self):
            self.calls = []
            self.active_version = None
            self.closed = False
            self._worker = None
            self.entered = threading.Event()
            self.release = threading.Event()
            self.running = 0
            self.max_running = 0

        def run(self, question, version, on_progress=None):
            self.calls.append((question, version))
            self.active_version = version
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            try:
                if question == 'hold':
                    self.entered.set()
                    if not self.release.wait(4):
                        raise RuntimeError('test gate timed out')
                if on_progress:
                    on_progress(dict(event='planning', step=1))
                reason = {'refuse':'model_refused','timeout':'timeout','fail':'backend_error'}.get(question,'answered')
                normal = reason in ('answered','model_refused')
                return dict(version='v1' if question=='wrong_version' else version,
                    answer=version if reason=='answered' else ABSTAIN if reason=='model_refused' else None,
                    reason=reason, normal_termination=normal, sources=[dict(chunk_id='c',filename='a.txt',text='private')], stats={})
            finally:
                self.running -= 1

        def close(self):
            self.closed = True

    class Tests(unittest.TestCase):
        def setUp(self):
            self.router=FakeRouter()

        def client(self, **kw):
            return TestClient(create_app(lambda:self.router, **kw))

        def test_models_and_lazy_health(self):
            with self.client() as c:
                self.assertEqual(c.get('/models').json(),dict(default='v2',models=dict(REGISTRY)))
                h=c.get('/health').json(); self.assertTrue(h['router_ready']); self.assertFalse(h['worker_alive'])
                self.assertEqual(self.router.calls,[])
            self.assertTrue(self.router.closed)

        def test_default_and_switch(self):
            with self.client() as c:
                for body,want in [({'question':'a'},'v2'),({'question':'a','version':'v1'},'v1'),({'question':'a','version':'v2'},'v2')]:
                    r=c.post('/ask',json=body); self.assertEqual(r.status_code,200); self.assertEqual(r.json()['version'],want);self.assertEqual(r.json()['answer'],want)
                    self.assertNotIn('text',r.json()['sources'][0])
                self.assertEqual([v for _,v in self.router.calls],['v2','v1','v2'])

        def test_langgraph_agent_api(self):
            with self.client() as client:
                models = client.get('/models').json()
                self.assertEqual(models['default'], 'v2')
                self.assertEqual(set(models['models']), {
                    'v1', 'v1-lang', 'v2', 'v2-lang'
                })
                body = {'question': 'q', 'version': 'v1-lang'}
                result = client.post('/ask', json=body)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()['version'], 'v1-lang')
                self.assertEqual(result.json()['answer'], 'v1-lang')
                self.assertNotIn('text', result.json()['sources'][0])
                stream = client.post('/ask/stream', json=body)
                self.assertEqual(stream.status_code, 200)
                self.assertIn('event: planning', stream.text)
                self.assertIn('event: final', stream.text)
                events = [json.loads(line[6:]) for line in stream.text.splitlines()
                          if line.startswith('data: ')]
                self.assertTrue(all(e['version'] == 'v1-lang' for e in events))
                self.assertEqual(events[-1]['answer'], 'v1-lang')
                self.assertEqual([e['seq'] for e in events], list(range(1, len(events) + 1)))
                self.assertEqual(len({e['request_id'] for e in events}), 1)


        def test_langchain_api(self):
            with self.client() as client:
                self.assertIn('v2-lang', client.get('/models').json()['models'])
                body = {'question': 'q', 'version': 'v2-lang'}
                result = client.post('/ask', json=body)
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()['version'], 'v2-lang')
                self.assertEqual(result.json()['answer'], 'v2-lang')
                stream = client.post('/ask/stream', json=body)
                self.assertIn('event: final', stream.text)
                events = [json.loads(line[6:]) for line in stream.text.splitlines()
                          if line.startswith('data: ')]
                self.assertEqual(events[-1]['version'], 'v2-lang')
                self.assertEqual(events[-1]['answer'], 'v2-lang')

        def test_validation(self):
            with self.client() as c:
                for b in [{'question':'a','version':'v3'},{'question':' '},{'question':123},{'question':'x'*6001},{'question':'a','version':None}]:
                    self.assertEqual(c.post('/ask',json=b).status_code,422)
                self.assertEqual(self.router.calls,[])

        def test_refusal(self):
            with self.client() as c:
                r=c.post('/ask',json={'question':'refuse','version':'v1'});self.assertEqual(r.status_code,200);self.assertEqual(r.json()['answer'],ABSTAIN);self.assertEqual(r.json()['sources'],[])

        def test_errors_no_fallback(self):
            with self.client() as c:
                for q,code in [('timeout',504),('fail',503),('wrong_version',500)]:
                    r=c.post('/ask',json={'question':q,'version':'v2'});self.assertEqual(r.status_code,code);self.assertIsNone(r.json()['answer']);self.assertEqual(r.json()['version'],'v2')
                self.assertEqual(len(self.router.calls),3)
                self.assertEqual(c.post('/ask',json={'question':'ok'}).status_code,200)

        def test_sse(self):
            with self.client() as c:
                r=c.post('/ask/stream',json={'question':'a','version':'v1'});self.assertEqual(r.status_code,200)
                events=[json.loads(l[6:]) for l in r.text.splitlines() if l.startswith('data: ')]
                self.assertIn('event: final',r.text);self.assertEqual(events[-1]['answer'],'v1');self.assertEqual({x['version'] for x in events},{'v1'});self.assertEqual([x['seq'] for x in events],list(range(1,len(events)+1)))
                r=c.post('/ask/stream',json={'question':'fail'});self.assertIn('event: error',r.text)

        def test_fifo_serialization(self):
            with self.client() as c, ThreadPoolExecutor(3) as pool:
                try:
                    first=pool.submit(c.post,'/ask',json={'question':'hold','version':'v1'})
                    self.assertTrue(self.router.entered.wait(2))
                    second=pool.submit(c.post,'/ask',json={'question':'second','version':'v2'})
                    deadline=time.monotonic()+2
                    while c.get('/health').json()['queue_depth']!=1 and time.monotonic()<deadline: time.sleep(.01)
                    self.assertEqual(c.get('/health').json()['queue_depth'],1)
                    third=pool.submit(c.post,'/ask',json={'question':'third','version':'v1'})
                    deadline=time.monotonic()+2
                    while c.get('/health').json()['queue_depth']!=2 and time.monotonic()<deadline: time.sleep(.01)
                    self.assertEqual(c.get('/health').json()['queue_depth'],2)
                finally:
                    self.router.release.set()
                for f in (first,second,third): self.assertEqual(f.result().status_code,200)
                self.assertEqual(self.router.max_running,1);self.assertEqual(self.router.calls,[('hold','v1'),('second','v2'),('third','v1')])

        def test_queue_full_and_timeout(self):
            with self.client(max_waiting=1,queue_timeout=.6) as c, ThreadPoolExecutor(2) as pool:
                try:
                    first=pool.submit(c.post,'/ask',json={'question':'hold'})
                    self.assertTrue(self.router.entered.wait(2))
                    second=pool.submit(c.post,'/ask',json={'question':'expire','version':'v1'})
                    deadline=time.monotonic()+.4
                    while c.get('/health').json()['queue_depth']!=1 and time.monotonic()<deadline: time.sleep(.005)
                    self.assertEqual(c.get('/health').json()['queue_depth'],1)
                    full=c.post('/ask',json={'question':'full'});self.assertEqual(full.status_code,503);self.assertEqual(full.json()['reason'],'queue_full')
                    expired=second.result(timeout=2);self.assertEqual(expired.status_code,504);self.assertEqual(expired.json()['version'],'v1');self.assertEqual(expired.json()['reason'],'queue_timeout')
                finally: self.router.release.set()
                self.assertEqual(first.result().status_code,200);self.assertEqual(self.router.calls,[('hold','v2')])

    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true',required=True)
    parser.parse_args()
    raise SystemExit(0 if self_test() else 1)
else:
    app=app_from_env()
