"""Offline checks for the Stage 7-6 validation script (no Docker/GPU needed)."""
import json
import unittest
from unittest.mock import patch
import check_final_deployment as check


def answer(request_id='a', queue=0.001):
    return {'request_id': request_id, 'reason': 'answered', 'normal_termination': True,
            'answer': 'StoredIQ supports TLS 1.2.', 'sources': [{'filename': 'example.txt'}],
            'queue_seconds': queue, 'execution_seconds': 2.0, 'seconds': queue + 2.0}


def stream():
    frames = [('queued', {}), ('started', {}), ('verification_completed', {'passed': True}),
              ('final', {**answer(), 'http_status': 200})]
    return [(kind, {**data, 'request_id': 'a', 'seq': i}) for i, (kind, data) in enumerate(frames, 1)]


def snapshot(n=0):
    return {'run_id': 'run', 'requests_total': n, 'status_counts': {'200': n},
            'normal_termination_total': n, 'server_errors_total': 0, 'validation_errors_total': 0,
            'gpu': {'available': True, 'devices': [{}]}, 'log_open': True, 'log_errors_total': 0}


class FinalValidationTests(unittest.TestCase):
    def test_normal_answer(self):
        self.assertEqual(check.normal_response(200, answer(), known=True)['source_count'], 1)

    def test_missing_sources(self):
        with self.assertRaises(RuntimeError):
            check.normal_response(200, {**answer(), 'sources': []})

    def test_refusal(self):
        data = {**answer(), 'reason': 'model_refused', 'answer': check.ABSTAIN, 'sources': []}
        self.assertEqual(check.normal_response(200, data)['reason'], 'model_refused')
        with self.assertRaises(RuntimeError):
            check.normal_response(200, data, known=True)

    def test_sse_parser(self):
        raw = [b': heartbeat\n', b'\n', b'event: queued\n', b'data: {"x": 1}\n', b'\n']
        self.assertEqual(list(check.parse_sse(raw)), [('queued', {'x': 1})])
        with self.assertRaises(RuntimeError):
            list(check.parse_sse(raw[:-1]))

    def test_sse_valid(self):
        self.assertTrue(check.validate_stream(stream())['verified_before_answer'])

    def test_sse_requires_verification(self):
        events = stream()
        events[2][1]['passed'] = False
        with self.assertRaises(RuntimeError):
            check.validate_stream(events)

    def test_sse_rejects_leak_and_wrong_id(self):
        for extra in ({'answer': 'leak'}, {'request_id': 'bad'}, {'seq': 99}):
            events = stream()
            events[1][1].update(extra)
            with self.assertRaises(RuntimeError):
                check.validate_stream(events)

    def test_concurrent(self):
        rows = [(200, answer('a')), (200, answer('b', 2.0))]
        self.assertEqual(check.batch_summary(rows, 4.1)['accepted'], 2)
        with self.assertRaises(RuntimeError):
            check.batch_summary(rows, 1.0)
        with self.assertRaises(RuntimeError):
            check.batch_summary([rows[0], rows[0]], 4.1)

    def test_saturation(self):
        rows = [(200, answer('a', 1.0)), (503, {'request_id': 'b', 'reason': 'queue_full',
                'normal_termination': False, 'execution_seconds': 0, 'queue_seconds': 0, 'seconds': .001})]
        self.assertEqual(check.batch_summary(rows, 3.0, saturation=True)['queue_full'], 1)
        with self.assertRaises(RuntimeError):
            check.batch_summary(rows[:1], 3.0, saturation=True)

    def test_metrics_match_and_mismatch(self):
        rows = [check.result_summary(200, answer())]
        after = snapshot(1)
        after.update(requests_total=2, validation_errors_total=1, status_counts={'200': 1, '422': 1})
        self.assertEqual(check.check_metrics(snapshot(), after, rows, 1)['requests_delta'], 2)
        after['run_id'] = 'changed'
        with self.assertRaises(RuntimeError):
            check.check_metrics(snapshot(), after, rows, 1)

    def test_request_logs(self):
        row = check.result_summary(200, answer())
        log = {**row, 'event': 'request_completed'}
        with patch.object(check.deploy, 'docker', return_value=json.dumps([log])):
            self.assertEqual(check.check_logs([row])['matched_request_logs'], 1)
        with patch.object(check.deploy, 'docker', return_value=json.dumps([{**log, 'question': 'raw'}])):
            with self.assertRaises(RuntimeError):
                check.check_logs([row])
        with patch.object(check.deploy, 'docker', return_value='[]'):
            with self.assertRaises(RuntimeError):
                check.check_logs([row])

    def test_worker_recovery_uses_container_pid(self):
        before = {'worker_pid': 10, 'worker_generation': 1, 'restart_successes': 0}
        after = {'worker_pid': 20, 'worker_generation': 2, 'restart_successes': 1, 'last_recovery_seconds': 3.0}
        with patch.object(check, 'healthy', side_effect=[before, after]), \
             patch.object(check.deploy, 'docker') as docker, \
             patch.object(check, 'get_json', return_value=(200, answer())):
            self.assertEqual(check.worker_recovery(8000)['new_pid'], 20)
            self.assertEqual(docker.call_args.args[-1], '10')

    def test_container_recovery_checks_restart(self):
        item = {'Id': 'container', 'RestartCount': 0, 'HostConfig': {'RestartPolicy': {'Name': 'on-failure', 'MaximumRetryCount': 3}}}
        after = {**item, 'RestartCount': 1, 'State': {'Health': {'Status': 'healthy'}}}
        with patch.object(check, 'healthy'), patch.object(check.deploy, 'inspect_container', side_effect=[item, after]), \
             patch.object(check.deploy, 'docker'), patch.object(check, 'metrics', side_effect=[{'run_id': 'old'}, {'run_id': 'new'}]), \
             patch.object(check, 'get_json', return_value=(200, answer())):
            self.assertEqual(check.container_recovery(8000)['restart_count_after'], 1)


if __name__ == '__main__':
    unittest.main()
