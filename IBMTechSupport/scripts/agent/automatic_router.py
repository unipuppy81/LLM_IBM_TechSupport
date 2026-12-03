"""일반 대화 자동 분기 5단계: CPU 원본 모델과 기존 GPU Router를 통합한다.

저장 경로: IBMTechSupport/scripts/agent/automatic_router.py
기존 네 가지 기술지원 서비스 및 내부 검증 정책은 유지한다. 자동 분기 결과에 제한적인 프로토콜 버전 검사를 추가한다.
원본 모델은 CPU 프로세스에서 상주하며 기술지원 Worker와 독립적으로 재사용한다.
현재 단계에서는 CLI 및 Python 인터페이스만 제공한다. API/UI 연동은 이후 진행한다.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import re
import threading
import time

if __package__:
    from .general_chat import GENERAL, IBM_SUPPORT, clean_question, clean_history
else:
    from general_chat import GENERAL, IBM_SUPPORT, clean_question, clean_history

LOG = logging.getLogger(__name__)
ABSTAIN = 'INSUFFICIENT_INFORMATION'
DEFAULT_VERSION = 'v2'
VERSIONS = ('v1', 'v1-lang', 'v1-mcp', 'v2', 'v2-lang')


_PROTOCOL_VERSION = re.compile(r'\b(TLS|SSL)\s*(?:v(?:ersion)?\s*)?([0-9]+(?:\.[0-9]+)+)(?![0-9A-Za-z]|\.[0-9])', re.IGNORECASE)


def support_version_matches(question, answer):
    """단일 TLS/SSL 버전 지원 질문에서 답변이 요청 버전을 명시하는지 검사한다.

    전체 의미 검증이 아니며, 버전을 명시하지 않은 정답도 보수적으로 보류한다.
    """
    requested = {(name.casefold(), version) for name, version in _PROTOCOL_VERSION.findall(question)}
    if len(requested) != 1 or not re.search(r'\bsupport(?:s|ed)?\b|지원', question, re.IGNORECASE):
        return True
    if not isinstance(answer, str):
        return False
    stated = {(name.casefold(), version) for name, version in _PROTOCOL_VERSION.findall(answer)}
    return requested <= stated


def _general_worker(connection, fixture, cpu_threads):
    """CPU 전용 원본 모델을 한 번 로드하고 요청별 분류 및 일반 답변을 수행한다."""
    try:
        if not fixture:
            import torch
            torch.set_num_threads(cpu_threads)
            if __package__:
                from .general_chat import GeneralChat
            else:
                from general_chat import GeneralChat
            runtime = GeneralChat(device='cpu')
        connection.send({'ok': True, 'result': 'ready'})
        while True:
            question, history = connection.recv()
            try:
                if fixture:
                    if question == 'sleep':
                        time.sleep(10)
                    route = IBM_SUPPORT if question.startswith('IBM') else GENERAL
                    score = .01 if route == IBM_SUPPORT else .99
                    result = dict(route=route, general_score=score, ibm_score=1-score,
                                  answer=None if route == IBM_SUPPORT else 'fixture answer',
                                  technical_question=question if route == IBM_SUPPORT else None)
                else:
                    result = runtime.run(question, history)
                connection.send({'ok': True, 'result': result})
            except Exception as exc:
                connection.send({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            connection.send({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
        except OSError:
            pass
    finally:
        connection.close()


class GeneralWorker:
    """프로세스 격리로 실제 요청 제한시간 초과 시 CPU 모델을 종료한다."""
    def __init__(self, startup_timeout=300., question_timeout=300., *, fixture=False,
                 cpu_threads=None):
        self.question_timeout = question_timeout
        threads = min(8, os.cpu_count() or 1) if cpu_threads is None else cpu_threads
        if type(threads) is not int or threads < 1:
            raise ValueError('cpu_threads must be a positive integer')
        ctx = mp.get_context('spawn')
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=_general_worker, args=(child, fixture, threads))
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            child.close()
            raise
        child.close()
        try:
            if self._receive(startup_timeout) != 'ready':
                raise RuntimeError('General worker startup handshake failed')
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            self.close()
            raise TimeoutError('General worker deadline exceeded')
        result = self.connection.recv()
        if not result['ok']:
            raise RuntimeError(result['error'])
        return result['result']

    def run(self, question, history=None):
        self.connection.send((question, history))
        return self._receive(self.question_timeout)

    def is_alive(self):
        return self.process.is_alive()

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(3)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(3)
        if self.process.is_alive():
            raise RuntimeError('General worker did not stop')
        self.process.join(1)
        self.connection.close()


class AutomaticRouter:
    """자동 분기 요청을 직렬화하고 일반 CPU Worker 및 기존 GPU Router를 재사용한다."""
    def __init__(self, technical_router=None, general_factory=GeneralWorker):
        if technical_router is None:
            if __package__:
                from .model_router import ModelRouter
            else:
                from model_router import ModelRouter
            technical_router = ModelRouter()
        self.technical = technical_router
        self.general_factory = general_factory
        self._general = None
        self._lock = threading.Lock()
        self._closed = False

    @property
    def active_version(self):
        """실제로 유지 중인 기술지원 GPU Worker의 버전을 반환한다."""
        return self.technical.active_version

    @property
    def _worker(self):
        """기존 API health에서 사용하는 기술지원 Worker 상태를 제공한다."""
        return self.technical._worker

    def _release_general(self):
        if self._general is not None:
            self._general.close()
            if self._general.is_alive():
                raise RuntimeError('Previous general worker remains alive')
            self._general = None

    def _activate_general(self):
        if self._general is None or not self._general.is_alive():
            self._release_general()
            self._general = self.general_factory()
            if not self._general.is_alive():
                self._release_general()
                raise RuntimeError('New general worker is not alive')

    def run(self, question, version=DEFAULT_VERSION, on_progress=None, *, history=None):
        """선택된 서비스 ID를 보존하고 실제 실행 경로를 별도 route 필드로 전달한다."""
        if version not in VERSIONS:
            raise ValueError('Unknown model version')
        question = clean_question(question)
        history = clean_history(history)
        with self._lock:
            if self._closed:
                raise RuntimeError('Automatic router is closed')
            started = time.monotonic()
            route = None
            classification = {}
            try:
                if on_progress:
                    on_progress({'event': 'classification_started'})
                self._activate_general()
                result = self._general.run(question, history)
                if not self._general.is_alive():
                    raise RuntimeError('General worker disconnected')
                candidate = result['route']
                if candidate not in (GENERAL, IBM_SUPPORT):
                    raise ValueError('Unknown classification route')
                classification = {k: result[k] for k in ('general_score', 'ibm_score')}
                import math
                if not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1
                           for v in classification.values()):
                    raise ValueError('Invalid classification scores')
                route = candidate
                if on_progress:
                    on_progress(dict(event='route_selected', route=route, **classification))
                if route == GENERAL:
                    answer = result['answer']
                    if not isinstance(answer, str) or not answer.strip() or answer.strip() == ABSTAIN:
                        raise ValueError('Invalid general answer')
                    return dict(version=version, route=route, classification=classification,
                                answer=answer, reason='answered', normal_termination=True,
                                sources=[], stats={}, seconds=time.monotonic()-started)
                if result['answer'] is not None:
                    raise ValueError('IBM route must not produce a general answer')
                # 원본 모델이 재작성한 질문만 기술지원 검색과 검증에 전달한다.
                # 재작성 실패 시 불완전한 원문으로 검색하거나 일반 답변으로 우회하지 않는다.
                technical_question = result['technical_question']
                if technical_question is None:
                    if on_progress:
                        on_progress({'event':'context_unresolved'})
                    return dict(version=version, route=route, classification=classification,
                                technical_question=None, answer=ABSTAIN, reason='model_refused',
                                normal_termination=True, sources=[], stats={'context_unresolved':True},
                                seconds=time.monotonic()-started)
                technical_question = clean_question(technical_question)
                if technical_question != question and on_progress:
                    on_progress({'event':'question_rewritten'})
                response = self.technical.run(technical_question, version=version, on_progress=on_progress)
                if response['version'] != version:
                    raise ValueError('Technical router returned wrong version')
                # 근거 검증을 통과하더라도 요청한 프로토콜 버전을 누락한 답변은 공개하지 않는다.
                if (response['reason'] == 'answered' and response['normal_termination'] is True
                        and not support_version_matches(technical_question, response['answer'])):
                    response = {**response, 'answer': ABSTAIN, 'reason': 'model_refused',
                                'sources': [], 'stats': {**response.get('stats', {}),
                                                         'protocol_version_mismatch': True}}
                return {**response, 'route': route, 'classification': classification,
                        'technical_question': technical_question,
                        'seconds': time.monotonic()-started}
            except Exception as exc:
                LOG.exception('Automatic routing failed')
                # 오류를 일반 대화나 다른 기술지원 서비스로 우회하지 않는다.
                try:
                    self._release_general()
                except Exception:
                    LOG.exception('General worker cleanup failed')
                return dict(version=version, route=route, classification=classification,
                            answer=None, reason='timeout' if isinstance(exc, TimeoutError) else 'backend_error',
                            normal_termination=False, sources=[], stats={}, seconds=time.monotonic()-started)

    def close(self):
        with self._lock:
            self._closed = True
            try:
                self._release_general()
            finally:
                self.technical.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def self_test():
    """실제 모델 없이 분기, Worker 재사용, 예외, 기록 및 프로세스 종료를 확인한다."""
    import unittest
    from unittest.mock import Mock

    class Tests(unittest.TestCase):
        def setUp(self):
            self.tech = Mock()
            self.tech.run.side_effect = lambda q, version, on_progress=None: dict(
                version=version, answer='IBM answer', reason='answered', normal_termination=True,
                sources=[{'filename':'doc.txt','chunk_id':'c'}], stats={'grounding':.8})
            self.general = Mock()
            self.general.is_alive.return_value = True
            self.general.close.side_effect = lambda: setattr(self.general.is_alive, 'return_value', False)
            self.general.run.side_effect = lambda q, h: dict(
                route=IBM_SUPPORT if q.startswith('IBM') else GENERAL,
                general_score=.01 if q.startswith('IBM') else .99,
                ibm_score=.99 if q.startswith('IBM') else .01,
                answer=None if q.startswith('IBM') else 'hello',
                technical_question=q if q.startswith('IBM') else None)
            self.factory = Mock(return_value=self.general)
            self.router = AutomaticRouter(self.tech, self.factory)
            self.addCleanup(self.router.close)

        def test_protocol_version_match(self):
            self.assertTrue(support_version_matches('Does StoredIQ support TLS 1.2?', 'TLS 1.2 is supported.'))
            self.assertFalse(support_version_matches('Does StoredIQ support TLS 1.9?', 'TLS 1.2 is supported.'))
            self.assertFalse(support_version_matches('Does StoredIQ support TLS 1.2?', 'TLS 1.20 is supported.'))
            self.assertTrue(support_version_matches('IBM question', 'IBM answer'))
            self.assertTrue(support_version_matches('Compare TLS 1.2 and TLS 1.3 support', 'TLS 1.2'))
        def test_protocol_version_mismatch_refuses(self):
            self.general.run.side_effect = None
            self.general.run.return_value = dict(route=IBM_SUPPORT, general_score=.01, ibm_score=.99,
                answer=None, technical_question='Does StoredIQ support TLS 1.9?')
            self.tech.run.side_effect = None
            self.tech.run.return_value = dict(version='v2', answer='StoredIQ supports TLS 1.2.',
                reason='answered', normal_termination=True, sources=[{'filename':'a.txt','chunk_id':'c'}],
                stats={'grounding':.99})
            result = self.router.run('그럼 1.9는?')
            self.assertEqual(result['answer'], ABSTAIN)
            self.assertEqual(result['reason'], 'model_refused')
            self.assertEqual(result['sources'], [])
            self.assertTrue(result['stats']['protocol_version_mismatch'])
        def test_lazy(self):
            self.factory.assert_not_called()
        def test_general_no_technical_call(self):
            r = self.router.run('hello', 'v1-lang')
            self.assertEqual((r['version'], r['route'], r['answer'], r['sources']),
                             ('v1-lang', GENERAL, 'hello', []))
            self.tech.run.assert_not_called()
        def test_four_technical_versions(self):
            for version in VERSIONS:
                r = self.router.run('IBM question', version)
                self.assertEqual((r['route'],r['version']), (IBM_SUPPORT,version))
                self.assertEqual(r['stats'], {'grounding':.8})
                self.assertTrue(r['sources'])
                self.tech.run.assert_called_with('IBM question',version=version,on_progress=None)
        def test_reuse_across_routes(self):
            for q in ('hello','IBM one','hello','IBM two'):
                self.router.run(q)
            self.factory.assert_called_once_with()
            self.assertEqual(self.tech.run.call_count,2)
            self.tech.close.assert_not_called()
        def test_history_and_progress(self):
            h = [{'role':'user','content':'hello'},{'role':'assistant','content':'hi'}]
            events=[]
            self.router.run('again',history=h,on_progress=events.append)
            self.general.run.assert_called_once_with('again',h)
            self.assertEqual([e['event'] for e in events],['classification_started','route_selected'])
        def test_failure_no_fallback(self):
            self.general.run.side_effect=TimeoutError()
            with self.assertLogs(LOG,level='ERROR'):
                r=self.router.run('hello')
            self.assertEqual(r['reason'],'timeout')
            self.assertIsNone(r['answer'])
            self.tech.run.assert_not_called()
            self.assertIsNone(self.router._general)
        def test_invalid_input(self):
            for q,v in [('', 'v2'),('ok','bad')]:
                with self.assertRaises(ValueError): self.router.run(q,v)
            self.factory.assert_not_called()
        def test_technical_refusal(self):
            self.tech.run.side_effect=None
            self.tech.run.return_value=dict(version='v2',answer=ABSTAIN,reason='model_refused',
                                             normal_termination=True,sources=[],stats={})
            r=self.router.run('IBM question')
            self.assertEqual((r['route'],r['reason'],r['answer']), (IBM_SUPPORT,'model_refused',ABSTAIN))
        def test_rewritten_question_reaches_technical_router(self):
            self.general.run.side_effect=None
            self.general.run.return_value=dict(route=IBM_SUPPORT,general_score=.01,ibm_score=.99,
                                               answer=None,technical_question='Does StoredIQ support TLS 1.9?')
            events=[]
            result=self.router.run('그럼 1.9는?', 'v1-lang', on_progress=events.append)
            self.tech.run.assert_called_once_with('Does StoredIQ support TLS 1.9?',
                                                version='v1-lang',on_progress=events.append)
            self.assertEqual(result['technical_question'],'Does StoredIQ support TLS 1.9?')
            self.assertEqual([e['event'] for e in events],
                             ['classification_started','route_selected','question_rewritten'])
        def test_unresolved_no_search(self):
            self.general.run.side_effect=None
            self.general.run.return_value=dict(route=IBM_SUPPORT,general_score=.01,ibm_score=.99,
                                               answer=None,technical_question=None)
            result=self.router.run('그럼?')
            self.assertEqual(result['reason'],'model_refused')
            self.assertEqual(result['sources'],[])
            self.assertTrue(result['stats']['context_unresolved'])
            self.tech.run.assert_not_called()
        def test_memory_uses_resolved_question(self):
            history=remember_turn([], '그럼 1.9는?', dict(route=IBM_SUPPORT,
                technical_question='Does StoredIQ support TLS 1.9?',reason='model_refused',
                normal_termination=True,answer=ABSTAIN))
            self.assertEqual(history[0]['content'],'Does StoredIQ support TLS 1.9?')
            self.assertEqual(history[1]['content'],ABSTAIN)
            self.assertEqual(remember_turn(history,'bad',dict(normal_termination=False)),history)
        def test_spawn_reuse_and_timeout(self):
            w=GeneralWorker(startup_timeout=20, question_timeout=.5, fixture=True)
            try:
                self.assertEqual(w.run('hello')['route'],GENERAL)
                self.assertEqual(w.run('IBM question')['route'],IBM_SUPPORT)
                with self.assertRaises(TimeoutError): w.run('sleep')
                self.assertFalse(w.is_alive())
            finally:
                w.close()
    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()


def remember_turn(history, question, result):
    """호출자별 대화 기록에 완료된 대화만 보존한다. 기술지원 거부도 주제는 유지한다."""
    history = clean_history(history)
    if not result.get('normal_termination') or result.get('reason') not in ('answered','model_refused'):
        return history
    if result.get('route') == IBM_SUPPORT:
        question = result.get('technical_question')
        if question is None:
            return history
    return clean_history(history + [{'role':'user','content':clean_question(question)},
                                    {'role':'assistant','content':result['answer']}])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--interactive', action='store_true')
    mode.add_argument('--question')
    parser.add_argument('--version', choices=VERSIONS, default=DEFAULT_VERSION)
    args=parser.parse_args()
    if args.self_test:
        return 0 if self_test() else 1
    with AutomaticRouter() as router:
        if not args.interactive:
            result=router.run(args.question,args.version)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result['normal_termination'] else 1
        history=[]
        version=args.version
        print('Automatic Router: Ready. /exit to quit, /new to clear history, /version <id> to switch.')
        while True:
            try:
                question=input('User> ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question=='/exit': break
            if question=='/new':
                history=[]
                continue
            if question.startswith('/version '):
                candidate=question.split(maxsplit=1)[1]
                if candidate in VERSIONS:
                    version=candidate
                    print('Selected:',version)
                else: print('Expected:',', '.join(VERSIONS))
                continue
            if not question: continue
            try:
                result=router.run(question,version,history=history)
                print(json.dumps(result,ensure_ascii=False,indent=2))
                history=remember_turn(history,question,result)
            except ValueError as exc:
                print('Invalid input:',exc)
    return 0


if __name__=='__main__':
    mp.freeze_support()
    raise SystemExit(main())
