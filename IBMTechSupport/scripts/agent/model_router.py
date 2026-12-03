"""Step 9-3: serial, versioned inference for the existing V1 and frozen V2.
Place in IBMTechSupport/scripts/agent/model_router.py.
The router owns at most one model worker. No API/UI or Docker changes yet.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
ABSTAIN = 'INSUFFICIENT_INFORMATION'
DEFAULT_VERSION = 'v2'
REGISTRY = MappingProxyType({
    'v1': 'Tool Calling Agent',
    'v1-lang': 'Tool Calling Agent (Lang)',
    'v1-mcp': 'Tool Calling Agent (MCP)',
    'v2': 'QLoRA RAG',
    'v2-lang': 'QLoRA RAG (Lang)',
})
LOG = logging.getLogger(__name__)


def _qlora_rag_worker(connection, fixture=False, backend='native'):
    """Import CUDA-related code only in the spawned worker."""
    try:
        if not fixture:
            if backend == 'native':
                from agent.qlora_rag_runtime import run_qlora_rag, ADAPTER
                run_rag = run_qlora_rag
            elif backend == 'langchain':
                if str(ROOT.parent) not in sys.path:
                    sys.path.insert(0, str(ROOT.parent))
                from IBMTechSupport.integrations.langchain.model import load_runtime
                from IBMTechSupport.integrations.langchain.pipeline import run_langchain_rag
                ADAPTER = load_runtime().ADAPTER
                run_rag = run_langchain_rag
            else:
                raise ValueError(f'Unknown RAG backend: {backend}')
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            for name in ('adapter_config.json', 'adapter_model.safetensors'):
                if not (ADAPTER / name).is_file():
                    raise FileNotFoundError(f'Missing V2 adapter asset: {name}')
        connection.send({'ok': True, 'result': 'ready'})
        while True:
            question = connection.recv()
            try:
                if fixture:
                    if question == 'sleep':
                        time.sleep(10)
                    result = dict(answer='fixture', reason='answered', normal_termination=True,
                                  sources=[], stats={})
                else:
                    result = run_rag(question)
                connection.send({'ok': True, 'result': result})
            except Exception as exc:
                LOG.exception('V2 inference failed')
                connection.send({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class QLoRARAGWorker:
    """Process isolation enables actual cancellation, not just an HTTP timeout."""
    def __init__(self, startup_timeout=300., question_timeout=300., *,
                 fixture=False, backend='native'):
        if backend not in ('native', 'langchain'):
            raise ValueError(f'Unknown RAG backend: {backend}')
        self.question_timeout = question_timeout
        ctx = mp.get_context('spawn')
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(
            target=_qlora_rag_worker, args=(child, fixture, backend)
        )
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            child.close()
            raise
        child.close()
        try:
            if self._receive(startup_timeout) != 'ready':
                raise RuntimeError('V2 startup handshake failed')
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            self.close()
            raise TimeoutError('V2 worker deadline exceeded')
        try:
            result = self.connection.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError('V2 worker disconnected') from exc
        if not result['ok']:
            raise RuntimeError(result['error'])
        return result['result']

    def is_alive(self):
        return self.process.is_alive()

    def run(self, question, on_progress=None):
        self.connection.send(question)
        return self._receive(self.question_timeout)

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(3)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(3)
        if self.process.is_alive():
            raise RuntimeError('V2 worker did not stop')
        self.process.join(1)
        self.connection.close()


class LangChainRAGWorker(QLoRARAGWorker):
    """기존 V2 프로세스 관리 기능으로 LangChain을 실행한다."""

    def __init__(self, startup_timeout=300., question_timeout=300., *, fixture=False):
        super().__init__(
            startup_timeout, question_timeout, fixture=fixture, backend='langchain'
        )


class ToolCallingWorker:
    """Keep the exact existing Harness and its original inference policy."""
    def __init__(self):
        from agent.agent_tool_calling import ModelProcess, Limits, Harness
        self.limits = Limits()
        self.limits.validate()
        self.worker = ModelProcess(ROOT, False, self.limits.startup_timeout)
        self.harness = Harness(self.worker, self.limits, optimize_reads=False)

    def is_alive(self):
        return self.worker.process.is_alive()

    def run(self, question, on_progress=None):
        return self.harness.run(question, on_progress=on_progress)

    def close(self):
        self.worker.close()
        if self.is_alive():
            raise RuntimeError('V1 worker did not stop')




class LangGraphAgentWorker(ToolCallingWorker):
    """기존 모델 프로세스를 재사용하고 StateGraph로 Agent를 실행한다."""

    def __init__(self):
        if str(ROOT.parent) not in sys.path:
            sys.path.insert(0, str(ROOT.parent))
        from agent.agent_tool_calling import ModelProcess, Limits
        from IBMTechSupport.integrations.langgraph.graph_pipeline import run_agent

        self.limits = Limits()
        self.limits.validate()
        self.run_agent = run_agent
        self.worker = ModelProcess(ROOT, False, self.limits.startup_timeout)

    def run(self, question, on_progress=None):
        """그래프에 모델 프로세스와 공개 진행 이벤트 콜백을 전달한다."""
        return self.run_agent(question, self.worker, self.limits, on_progress=on_progress)


class MCPAgentWorker:
    """Reuse Qwen/NLI worker; create and close one MCP session per request."""

    def __init__(self):
        if str(ROOT.parent) not in sys.path:
            sys.path.insert(0, str(ROOT.parent))
        from IBMTechSupport.integrations.mcp.mcp_pipeline import ModelWorker, run_agent
        self.worker = ModelWorker()
        self.run_agent = run_agent
        self.process = None
        try:
            asyncio.run(self.worker.start())
            self.process = self.worker.process
        except BaseException:
            self.close()
            raise

    def is_alive(self):
        return self.process is not None and self.process.is_alive()

    def run(self, question, on_progress=None):
        if not self.is_alive():
            raise RuntimeError('MCP model worker unavailable')
        # ModelWorker uses multiprocessing pipes, not loop-bound async resources.
        # run_agent owns all MCP session and LangGraph tasks inside this loop.
        return asyncio.run(self.run_agent(question, self.worker, on_progress=on_progress))

    def close(self):
        process = self.process if self.process is not None else self.worker.process
        try:
            self.worker.close()
        finally:
            # Retain the handle to verify actual termination even if close clears it.
            if process is not None and process.pid is not None:
                self.process = process
                if process.is_alive():
                    process.terminate()
                    process.join(3)
                if process.is_alive():
                    process.kill()
                    process.join(3)
                if process.is_alive():
                    raise RuntimeError('MCP model worker did not stop; switch blocked')
            self.process = None


class ModelRouter:
    """Lazy switch, serialized calls, no silent fallback or answer replay."""
    def __init__(self, factories=None):
        self.factories = dict(factories) if factories is not None else {
            'v1': ToolCallingWorker,
            'v1-lang': LangGraphAgentWorker,
            'v1-mcp': MCPAgentWorker,
            'v2': QLoRARAGWorker,
            'v2-lang': LangChainRAGWorker,
        }
        if set(self.factories) != set(REGISTRY):
            raise ValueError('Registry and worker factories differ')
        self._lock = threading.Lock()
        self._worker = None
        self.active_version = None
        self._closed = False
        self._usable = False

    def _release(self):
        self._usable = False
        if self._worker is not None:
            self._worker.close()
            if self._worker.is_alive():
                raise RuntimeError('Previous worker remains alive; switch blocked')
        self._worker = None
        self.active_version = None

    def _activate(self, version):
        if self._usable and self.active_version == version and self._worker is not None and self._worker.is_alive():
            return
        self._release()
        self._worker = self.factories[version]()
        self.active_version = version
        if not self._worker.is_alive():
            self._release()
            raise RuntimeError('New worker is not alive')
        self._usable = True

    def run(self, question, version=DEFAULT_VERSION, on_progress=None):
        if not isinstance(version, str) or version not in REGISTRY:
            raise ValueError(f'Unknown model version; expected one of {tuple(REGISTRY)}')
        if not isinstance(question, str) or not question.strip() or len(question) > 6000:
            raise ValueError('Expected a nonempty question of at most 6000 characters')
        with self._lock:
            if self._closed:
                raise RuntimeError('Router is closed')
            started = time.monotonic()
            try:
                self._activate(version)
                raw = self._worker.run(question.strip(), on_progress=on_progress)
                reason = raw['reason']
                if not self._worker.is_alive() and reason != 'timeout':
                    reason = 'backend_error'
                normal = raw['normal_termination'] is True and reason in ('answered', 'model_refused')
                answer = raw['answer'] if normal else None
                if normal and (not isinstance(answer, str) or not answer.strip()
                               or (answer == ABSTAIN) != (reason == 'model_refused')):
                    raise ValueError('Inconsistent worker response')
                sources = [{k: d[k] for k in ('evidence_id', 'chunk_id', 'filename') if k in d}
                           for d in raw.get('sources', [])] if reason == 'answered' and normal else []
                if reason in ('timeout', 'backend_error') or not self._worker.is_alive():
                    self._release()
                return dict(version=version, answer=answer, reason=reason,
                            normal_termination=normal, sources=sources, stats=raw.get('stats', {}),
                            seconds=time.monotonic()-started)
            except Exception as exc:
                LOG.exception('Router request failed for %s', version)
                try:
                    self._release()
                except Exception:
                    LOG.exception('Worker cleanup failed; further switching requires successful cleanup')
                return dict(version=version, answer=None,
                            reason='timeout' if isinstance(exc, TimeoutError) else 'backend_error',
                            normal_termination=False, sources=[], stats={},
                            seconds=time.monotonic()-started)

    def close(self):
        with self._lock:
            self._closed = True
            self._release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def self_test():
    import unittest
    from unittest.mock import Mock

    class Tests(unittest.TestCase):
        def setUp(self):
            self.events = []
            self.workers = []
            def factory(version):
                def create():
                    assert not any(w.is_alive() for w in self.workers)
                    self.events.append('start:'+version)
                    w = Mock()
                    w.is_alive.return_value = True
                    w.run.return_value = dict(answer=version, reason='answered', normal_termination=True,
                                              sources=[{'chunk_id':'c','filename':'doc.txt','text':'private'}], stats={})
                    def close():
                        self.events.append('close:'+version)
                        w.is_alive.return_value = False
                    w.close.side_effect = close
                    self.workers.append(w)
                    return w
                return create
            self.router = ModelRouter({v:factory(v) for v in REGISTRY})
            self.addCleanup(self.router.close)

        def test_default_and_reuse(self):
            for _ in range(2):
                self.assertEqual(self.router.run('q')['version'], 'v2')
            self.assertEqual(self.events, ['start:v2'])

        def test_switch_both_directions(self):
            for v in ('v1','v2','v1'):
                self.assertEqual(self.router.run('q',v)['answer'],v)
            self.assertEqual(self.events, ['start:v1','close:v1','start:v2','close:v2','start:v1'])

        def test_langgraph_agent_switch(self):
            versions = ('v1', 'v1-lang', 'v2',
                        'v2-lang', 'v1-lang', 'v1')
            for version in versions:
                result = self.router.run('q', version)
                self.assertEqual(result['version'], version)
                self.assertEqual(result['answer'], version)
                self.assertEqual(sum(w.is_alive() for w in self.workers), 1)
            expected = ['start:' + versions[0]]
            for previous, current in zip(versions, versions[1:]):
                expected.extend(['close:' + previous, 'start:' + current])
            self.assertEqual(self.events, expected)

        def test_langgraph_agent_worker_delegation(self):
            worker = LangGraphAgentWorker.__new__(LangGraphAgentWorker)
            worker.worker = Mock()
            worker.limits = Mock()
            worker.run_agent = Mock(return_value={'answer': 'fixture'})
            progress = Mock()
            self.assertEqual(worker.run('q', progress), {'answer': 'fixture'})
            worker.run_agent.assert_called_once_with(
                'q', worker.worker, worker.limits, on_progress=progress
            )



        def test_mcp_switch_and_reuse(self):
            versions = ('v1', 'v1-mcp', 'v1-mcp', 'v1-lang', 'v2', 'v1-mcp')
            for version in versions:
                result = self.router.run('q', version)
                self.assertEqual(result['version'], version)
                self.assertEqual(result['answer'], version)
                self.assertEqual(sum(w.is_alive() for w in self.workers), 1)
                self.assertNotIn('text', result['sources'][0])
            self.assertEqual(self.events, [
                'start:v1', 'close:v1', 'start:v1-mcp', 'close:v1-mcp',
                'start:v1-lang', 'close:v1-lang', 'start:v2', 'close:v2', 'start:v1-mcp',
            ])

        def test_mcp_worker_delegation(self):
            from unittest.mock import AsyncMock
            worker = MCPAgentWorker.__new__(MCPAgentWorker)
            worker.worker = Mock()
            worker.process = Mock()
            worker.process.is_alive.return_value = True
            worker.run_agent = AsyncMock(return_value={'answer': 'fixture'})
            progress = Mock()
            self.assertEqual(worker.run('q', progress), {'answer': 'fixture'})
            worker.run_agent.assert_awaited_once_with('q', worker.worker, on_progress=progress)

        def test_langchain_switch(self):
            for version in ('v2', 'v2-lang', 'v2'):
                result = self.router.run('q', version)
                self.assertEqual(result['version'], version)
                self.assertEqual(result['answer'], version)
            self.assertEqual(self.events, [
                'start:v2', 'close:v2', 'start:v2-lang',
                'close:v2-lang', 'start:v2',
            ])

        def test_langchain_worker_fixture(self):
            worker = LangChainRAGWorker(startup_timeout=20, fixture=True)
            try:
                self.assertEqual(worker.run('q')['answer'], 'fixture')
            finally:
                worker.close()

        def test_invalid(self):
            for v,q in [('v3','q'),('v1',' '),('v2','x'*6001)]:
                with self.assertRaises(ValueError): self.router.run(q,v)
            self.assertFalse(self.events)

        def test_refusal(self):
            self.router.run('q','v1')
            self.workers[0].run.return_value.update(answer=ABSTAIN, reason='model_refused')
            r=self.router.run('q','v1')
            self.assertTrue(r['normal_termination'])
            self.assertEqual(r['answer'],ABSTAIN)
            self.assertEqual(r['sources'],[])

        def test_failure_no_fallback(self):
            self.router.run('q','v2')
            self.workers[0].run.side_effect=TimeoutError()
            with self.assertLogs(LOG,level='ERROR'):
                r=self.router.run('q','v2')
            self.assertEqual(r['reason'],'timeout')
            self.assertIsNone(r['answer'])
            self.assertIsNone(self.router.active_version)
            self.assertEqual(self.events,['start:v2','close:v2'])

        def test_no_switch_if_worker_stays_alive(self):
            self.router.run('q','v1')
            w=self.workers[0]
            saved=w.close.side_effect
            w.close.side_effect=lambda:None
            try:
                with self.assertLogs(LOG,level='ERROR'):
                    r=self.router.run('q','v2')
                self.assertFalse(r['normal_termination'])
                self.assertEqual(self.events,['start:v1'])
            finally:
                w.close.side_effect=saved

        def test_public_sources(self):
            r=self.router.run('q')
            self.assertEqual(r['sources'],[{'chunk_id':'c','filename':'doc.txt'}])

        def test_concurrent_requests_serialized(self):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(lambda v:self.router.run('q',v),['v1','v2','v1','v2']))
            self.assertEqual([r['answer'] for r in results],['v1','v2','v1','v2'])
            self.assertEqual(sum(w.is_alive() for w in self.workers),1)

        def test_spawn_worker_timeout(self):
            w=QLoRARAGWorker(startup_timeout=20,question_timeout=.2,fixture=True)
            try:
                self.assertEqual(w.run('q')['answer'],'fixture')
                with self.assertRaises(TimeoutError): w.run('sleep')
                self.assertFalse(w.is_alive())
            finally: w.close()

    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    return 0 if result.wasSuccessful() else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test',action='store_true')
    mode.add_argument('--list',action='store_true')
    mode.add_argument('--question')
    parser.add_argument('--version',choices=tuple(REGISTRY),default=DEFAULT_VERSION)
    parser.add_argument('--compare',action='store_true',help='Run all registered services sequentially on the same question')
    args=parser.parse_args()
    if args.self_test: return self_test()
    if args.list:
        print(json.dumps({'default':DEFAULT_VERSION,'models':dict(REGISTRY)},indent=2)); return 0
    with ModelRouter() as router:
        results=[router.run(args.question,v) for v in (REGISTRY if args.compare else (args.version,))]
    print(json.dumps(results if args.compare else results[0],ensure_ascii=False,indent=2))
    return 0 if all(r['normal_termination'] for r in results) else 1


if __name__=='__main__':
    mp.freeze_support()
    raise SystemExit(main())
