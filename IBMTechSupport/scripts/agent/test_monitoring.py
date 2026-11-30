"""No-GPU integration tests for the Stage 7-4 serving hooks."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

from fastapi.testclient import TestClient
from agent.monitoring import Monitor, gpu_sample
from agent.serve_agent import create_app
from agent.test_serve_agent import FakeProcess


def sample():
    return {'available': True, 'reason': None, 'devices': [{'index': '0', 'memory_used_mib': 123}]}


class MonitoringTests(unittest.TestCase):
    def read(self, directory):
        return [json.loads(line) for line in (Path(directory) / 'agent.jsonl').read_text(encoding='utf-8').splitlines()]

    def test_requests_and_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = Monitor(directory, sample_gpu=sample)
            app = create_app(worker_factory=lambda _: FakeProcess(), monitor=monitor)
            with TestClient(app) as client:
                self.assertEqual(client.get('/metrics').json()['requests_total'], 0)
                response = client.post('/ask', json={'question': 'PRIVATE_QUESTION'})
                self.assertEqual(response.status_code, 200)
                stream = client.post('/ask/stream', json={'question': 'PRIVATE_QUESTION'})
                self.assertIn('event: final', stream.text)
                self.assertEqual(client.post('/ask', json={'question': ''}).status_code, 422)
                self.assertEqual(client.post('/ask', json={'question': '  '}).status_code, 422)
                metrics = client.get('/metrics').json()
                self.assertEqual(metrics['requests_total'], 4)
                self.assertEqual(metrics['normal_termination_total'], 2)
                self.assertEqual(metrics['client_rejections_total'], 2)
                self.assertEqual(metrics['validation_errors_total'], 1)
                self.assertEqual(metrics['latency_sample_count'], 3)
                self.assertEqual(metrics['normal_termination_pct'], 50)
                self.assertEqual(metrics['worker']['status'], 'ready')
            rows = self.read(directory)
            completed = [r for r in rows if r['event'] == 'request_completed']
            self.assertEqual(len(completed), 4)
            self.assertEqual(completed[0]['request_id'], response.json()['request_id'])
            self.assertNotIn('PRIVATE_QUESTION', json.dumps(rows))
            self.assertNotIn('StoredIQ supports TLS', json.dumps(rows))
            self.assertEqual(rows[-1]['event'], 'server_stopped')

    def test_failure_and_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = Monitor(directory, sample_gpu=sample)
            workers = iter([FakeProcess('timeout'), FakeProcess('refuse')])
            with TestClient(create_app(worker_factory=lambda _: next(workers), monitor=monitor)) as client:
                response = client.post('/ask/stream', json={'question': 'x'})
                self.assertIn('event: error', response.text)
                deadline = time.monotonic() + 3
                while client.get('/health').json()['restart_successes'] != 1 and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual(client.post('/ask', json={'question': 'x'}).json()['reason'], 'model_refused')
                metrics = client.get('/metrics').json()
                self.assertEqual(metrics['server_errors_total'], 1)
                self.assertEqual(metrics['status_counts'], {'504': 1, '200': 1})
                self.assertEqual(metrics['worker']['restart_successes'], 1)
            self.assertIn('worker_recovery_completed', [r['event'] for r in self.read(directory)])

    def test_rotation_and_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            monitor = Monitor(directory, max_bytes=250, backups=2, window=2)
            monitor.start()
            for n in range(8):
                monitor.request(request_id=str(n), status=200, reason='answered', normal=True,
                                queue=0, execution=n, elapsed=n)
            self.assertEqual(monitor.snapshot()['latency_seconds']['total']['p95'], 7)
            self.assertEqual(monitor.snapshot()['latency_sample_count'], 2)
            self.assertEqual(monitor.snapshot()['log_errors_total'], 0)
            monitor.close()
            self.assertEqual(len(list(Path(directory).glob('agent.jsonl*'))), 3)
            monitor.start()
            self.assertEqual(monitor.snapshot()['requests_total'], 0)
            monitor.close()

    def test_gpu_sampling_and_unavailable(self):
        with patch('agent.monitoring.shutil.which', return_value='/fake/nvidia-smi'), patch('agent.monitoring.subprocess.run', return_value=CompletedProcess([], 0, '0, RTX, [N/A], 123, 456\n', '')):
            result = gpu_sample()
            self.assertTrue(result['available'])
            self.assertIsNone(result['devices'][0]['utilization_percent'])
            self.assertEqual(result['devices'][0]['memory_used_mib'], 123)
        with patch('agent.monitoring.shutil.which', return_value=None), patch('agent.monitoring.Path.is_file', return_value=False):
            self.assertFalse(gpu_sample()['available'])
        with tempfile.TemporaryDirectory() as directory:
            with TestClient(create_app(worker_factory=lambda _: FakeProcess(), monitor=Monitor(directory, sample_gpu=sample))) as client:
                deadline = time.monotonic() + 2
                while not client.get('/metrics').json()['gpu']['available'] and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(client.get('/metrics').json()['gpu']['available'])

    def test_log_failure_does_not_break_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'not_a_directory'
            path.write_text('x')
            with TestClient(create_app(worker_factory=lambda _: FakeProcess(), monitor=Monitor(path, sample_gpu=sample))) as client:
                self.assertEqual(client.post('/ask', json={'question': 'x'}).status_code, 200)
                metrics = client.get('/metrics').json()
                self.assertGreater(metrics['log_errors_total'], 0)
                self.assertFalse(metrics['log_open'])

    def test_monitor_disabled(self):
        with TestClient(create_app(worker_factory=lambda _: FakeProcess())) as client:
            self.assertEqual(client.get('/metrics').status_code, 404)
            self.assertEqual(client.get('/health').status_code, 200)


if __name__ == '__main__':
    unittest.main()
