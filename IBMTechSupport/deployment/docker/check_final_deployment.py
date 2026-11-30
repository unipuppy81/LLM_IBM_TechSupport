"""Stage 7-6 live checks. Run against an idle, local Stage 7-5 deployment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.request

import local_deploy as deploy

QUESTION = 'Does StoredIQ support TLS 1.2?'
OUTSIDE = 'What is the capital of France?'
ABSTAIN = 'INSUFFICIENT_INFORMATION'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def open_local(port, endpoint, payload=None, timeout=480):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(f'http://127.0.0.1:{port}/{endpoint}', data=data,
                                 headers={'Content-Type': 'application/json'})
    try:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        return exc


def get_json(port, endpoint, payload=None, timeout=480):
    with open_local(port, endpoint, payload, timeout) as response:
        return response.code, json.load(response)


def healthy(port):
    code, h = get_json(port, 'health', timeout=5)
    require(code == 200 and deploy.ready(h), 'Server not ready / baseline disabled')
    require(not h['busy'] and h['queue_depth'] == 0, 'Service must be idle')
    return h


def metrics(port):
    code, data = get_json(port, 'metrics', timeout=5)
    require(code == 200, 'Metrics endpoint unavailable')
    return data


def result_summary(code, data):
    return {'http_status': code, **{k: data.get(k) for k in (
        'request_id', 'reason', 'normal_termination', 'queue_seconds', 'execution_seconds', 'seconds')},
        'source_count': len(data.get('sources') or [])}


def normal_response(code, data, known=False):
    require(code == 200 and data.get('normal_termination') is True, f'Unexpected termination: {code}/{data.get("reason")}')
    require(isinstance(data.get('request_id'), str) and data['request_id'], 'Missing request ID')
    for key in ('queue_seconds', 'execution_seconds', 'seconds'):
        value = data.get(key)
        require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, f'Invalid {key}')
    reason = data.get('reason')
    if reason == 'answered':
        require(isinstance(data.get('answer'), str) and data['answer'].strip() and data['answer'] != ABSTAIN, 'Missing answer')
        require(bool(data.get('sources')), 'Answered without sources')
        if known:
            require(re.search(r'TLS\s*1\.2', data['answer'], re.I) is not None, 'Expected TLS 1.2 reference missing')
    elif reason == 'model_refused':
        require(not known, 'Known-answer smoke question refused')
        require(data.get('answer') == ABSTAIN and data.get('sources') == [], 'Invalid refusal contract')
    else:
        raise RuntimeError(f'Unexpected reason: {reason}')
    return result_summary(code, data)


def parse_sse(lines):
    kind, parts = None, []
    for raw in lines:
        line = raw.decode('utf-8').rstrip('\r\n') if isinstance(raw, bytes) else raw.rstrip('\r\n')
        if not line:
            if kind is not None and parts:
                yield kind, json.loads('\n'.join(parts))
            kind, parts = None, []
        elif line.startswith('event:'):
            kind = line[6:].lstrip()
        elif line.startswith('data:'):
            parts.append(line[5:].lstrip())
    require(kind is None and not parts, 'Incomplete SSE frame')


def validate_stream(events):
    require(len(events) >= 3, 'Too few SSE events')
    require([k for k, _ in events[:2]] == ['queued', 'started'], 'Invalid initial SSE order')
    request_id = events[0][1].get('request_id')
    for i, (kind, data) in enumerate(events, 1):
        require(data.get('request_id') == request_id and data.get('seq') == i, 'Invalid SSE ID/sequence')
        if i < len(events):
            require(kind not in {'final', 'error'} and 'answer' not in data and 'candidate' not in data,
                    'Premature answer or terminal event')
    kind, data = events[-1]
    require(kind == 'final', f'SSE did not finish successfully: {kind}')
    require(any(k == 'verification_completed' and d.get('passed') is True for k, d in events[:-1]), 'No successful verification before answer')
    require(data.get('http_status') == 200, 'SSE terminal HTTP status not 200')
    summary = normal_response(200, data, known=True)
    return {**summary, 'event_count': len(events), 'verified_before_answer': True}


def streaming(port):
    start = time.monotonic()
    first = None
    events = []
    with open_local(port, 'ask/stream', {'question': QUESTION}) as response:
        require(response.code == 200 and response.headers.get('Content-Type', '').startswith('text/event-stream'), 'Expected SSE response')
        for event in parse_sse(response):
            if first is None:
                first = time.monotonic() - start
            events.append(event)
    return {**validate_stream(events), 'first_event_seconds': first, 'client_seconds': time.monotonic() - start}


def batch(port, n):
    gate = threading.Barrier(n)
    def request():
        gate.wait(timeout=15)
        return get_json(port, 'ask', {'question': QUESTION})
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=n) as executor:
        futures = [executor.submit(request) for _ in range(n)]
        rows = [f.result() for f in futures]
    return rows, time.monotonic() - start


def batch_summary(rows, elapsed, saturation=False):
    summaries = []
    for code, data in rows:
        if saturation and code == 503 and data.get('reason') == 'queue_full':
            require(data.get('normal_termination') is False and data.get('execution_seconds') == 0,
                    'Rejected request unexpectedly executed')
            summaries.append(result_summary(code, data))
        else:
            summaries.append(normal_response(code, data))
    ids = [r['request_id'] for r in summaries]
    require(all(ids) and len(set(ids)) == len(ids), 'Missing/duplicate request IDs')
    accepted = [r for r in summaries if r['http_status'] == 200]
    require(bool(accepted), 'No accepted requests')
    require(sum(r['execution_seconds'] for r in accepted) <= elapsed + 0.25,
            'Execution timing inconsistent with serial worker')
    require(any(r['queue_seconds'] > .1 for r in accepted), 'No observable queue wait')
    rejected = len(summaries) - len(accepted)
    if saturation:
        require(rejected >= 1, 'Queue saturation not observed')
    return {'requests': summaries, 'elapsed_seconds': elapsed, 'accepted': len(accepted),
            'queue_full': rejected, 'accepted_per_second': len(accepted) / elapsed}


def check_metrics(before, after, rows, validation_count):
    require(before['run_id'] == after['run_id'], 'Server restarted during measurement')
    expected = len(rows) + validation_count
    require(after['requests_total'] - before['requests_total'] == expected, 'Unexpected request count delta (other clients or dropped metrics)')
    counts = Counter(str(row['http_status']) for row in rows)
    counts['422'] += validation_count
    for status in set(before['status_counts']) | set(after['status_counts']) | set(counts):
        require(after['status_counts'].get(status, 0) - before['status_counts'].get(status, 0) == counts[status], f'HTTP status metric mismatch: {status}')
    require(after['normal_termination_total'] - before['normal_termination_total'] == sum(r['normal_termination'] is True for r in rows), 'Normal termination count mismatch')
    require(after['server_errors_total'] - before['server_errors_total'] == sum(r['http_status'] >= 500 for r in rows), 'Server error count mismatch')
    require(after['validation_errors_total'] - before['validation_errors_total'] == validation_count, 'Validation metric mismatch')
    require(after['gpu']['available'] is True and after['gpu']['devices'], 'GPU metrics unavailable')
    require(after['log_open'] is True and after['log_errors_total'] == 0, 'Logging unavailable/errors')
    return {'requests_delta': expected, 'status_delta': dict(counts), 'gpu': after['gpu'], 'log_errors_total': after['log_errors_total']}


LOG_CHECK = '''import json, pathlib, sys
ids=set(json.loads(sys.argv[1])); found=[]
for path in pathlib.Path('/var/log/ibm-agent').glob('agent.jsonl*'):
    if not path.is_file(): continue
    for line in path.open(encoding='utf-8'):
        try: row=json.loads(line)
        except ValueError: continue
        if row.get('event')=='request_completed' and row.get('request_id') in ids:
            found.append(row)
print(json.dumps(found))'''


def check_logs(rows):
    ids = [r['request_id'] for r in rows]
    logs = json.loads(deploy.docker('exec', deploy.CONTAINER, 'python', '-c', LOG_CHECK, json.dumps(ids), capture=True))
    require(Counter(r['request_id'] for r in logs) == Counter(ids), 'Missing/duplicate request log')
    expected = {r['request_id']: r for r in rows}
    for log in logs:
        row = expected[log['request_id']]
        require(not {'question', 'answer', 'prompt', 'content'} & log.keys(), 'Raw question/answer field in log')
        require(all(log.get(key) == row.get(key) for key in ('http_status', 'reason', 'normal_termination', 'queue_seconds', 'execution_seconds', 'seconds')), 'Log/API mismatch')
    return {'matched_request_logs': len(logs), 'raw_text_fields_found': False}


def poll(fn, timeout=360):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = fn()
            if value:
                return value
        except (OSError, ValueError, deploy.DeploymentError, RuntimeError):
            pass
        time.sleep(2)
    raise RuntimeError('Recovery readiness timed out; inspect status.ps1 and logs.ps1')


def worker_recovery(port):
    before = healthy(port)
    pid = before['worker_pid']
    require(type(pid) is int and pid > 1, 'Unsafe worker PID')
    # The PID comes from this container's /health, not a Windows host PID.
    start = time.monotonic()
    deploy.docker('exec', deploy.CONTAINER, 'python', '-c',
                  'import os,signal,sys; os.kill(int(sys.argv[1]),signal.SIGKILL)', str(pid))
    def recovered():
        h = healthy(port)
        return h if h['worker_generation'] > before['worker_generation'] and h['restart_successes'] > before['restart_successes'] and h['worker_pid'] != pid else None
    after = poll(recovered)
    recovery_elapsed = time.monotonic() - start
    result = normal_response(*get_json(port, 'ask', {'question': QUESTION}), known=True)
    return {'old_pid': pid, 'new_pid': after['worker_pid'], 'generation': after['worker_generation'],
            'restart_successes': after['restart_successes'], 'recovery_seconds': after['last_recovery_seconds'],
            'including_poll_seconds': recovery_elapsed, 'post_recovery_request': result}


KILL_SERVER = '''import os, pathlib, signal
pids=[]
for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit() or int(p.name)<=1 or int(p.name)==os.getpid(): continue
    try: args=(p/'cmdline').read_bytes().split(b'\\0')
    except OSError: continue
    if b'uvicorn' in args and b'agent.serve_chat:app' in args: pids.append(int(p.name))
assert len(pids)==1, 'Expected exactly one Uvicorn process'
os.kill(pids[0], signal.SIGKILL)'''


def container_recovery(port):
    healthy(port)
    item = deploy.inspect_container()
    policy = item['HostConfig']['RestartPolicy']
    require(policy.get('Name') == 'on-failure' and policy.get('MaximumRetryCount') == 3, 'Expected on-failure:3 restart policy')
    old_run = metrics(port)['run_id']
    old_count = item['RestartCount']
    start = time.monotonic()
    # exec can disconnect as the container exits; actual restart is checked below.
    try:
        deploy.docker('exec', deploy.CONTAINER, 'python', '-c', KILL_SERVER)
    except deploy.DeploymentError:
        pass
    def recovered():
        current = deploy.inspect_container()
        if not current or current['Id'] != item['Id'] or current['RestartCount'] <= old_count:
            return None
        if current['State'].get('Health', {}).get('Status') != 'healthy':
            return None
        healthy(port)
        return current if metrics(port)['run_id'] != old_run else None
    current = poll(recovered)
    recovery_seconds = time.monotonic() - start
    result = normal_response(*get_json(port, 'ask', {'question': QUESTION}), known=True)
    return {'restart_count_before': old_count, 'restart_count_after': current['RestartCount'],
            'recovery_seconds_including_poll': recovery_seconds, 'post_recovery_request': result}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--saturation', action='store_true', help='Optional burst of queue_capacity+2 requests (max 16)')
    p.add_argument('--worker-recovery', action='store_true', help='Opt in: kill idle model worker inside local container')
    p.add_argument('--container-recovery', action='store_true', help='Opt in: kill local Uvicorn; verify Docker restart')
    p.add_argument('--output', type=Path, default=None)
    args = p.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.output or deploy.PROJECT / 'evaluate_results' / f'stage7_6_{stamp}.json'
    report = {'started_utc': stamp, 'checks': {}, 'limitations': ['Smoke checks do not establish answer accuracy, sustained throughput or home PC compatibility.', 'Out-of-domain response is diagnostic; manual answer review required.']}
    def step(name, fn):
        try:
            result = fn()
        except Exception as exc:
            report['checks'][name] = {'status': 'FAIL', 'detail': str(exc)}
            print(f'{name}: FAIL ({exc})', flush=True)
            raise
        report['checks'][name] = {'status': 'PASS', 'result': result}
        print(f'{name}: PASS', flush=True)
        return result
    def setup():
        require(deploy.docker('info', '--format', '{{.OSType}}', capture=True) == 'linux', 'Linux Docker backend required')
        # Refuse remote TCP/SSH engines; Docker Desktop on Windows uses named pipes.
        import os
        require(not os.environ.get('DOCKER_HOST'), 'Unset DOCKER_HOST before local validation')
        context = json.loads(deploy.docker('context', 'inspect', capture=True))[0]
        require(context['Endpoints']['docker']['Host'].startswith('npipe://'), 'Expected local Windows Docker context')
        item = deploy.inspect_container()
        require(item and item['State'].get('Health', {}).get('Status') == 'healthy', 'Start with start.ps1 first')
        port = deploy.actual_port(item)
        h = healthy(port)
        mounts = {m['Destination']: m for m in item['Mounts']}
        for path in ('/assets/hf-hub', '/app/IBMTechSupport/models', '/app/IBMTechSupport/data'):
            require(mounts[path]['Type'] == 'bind' and mounts[path]['RW'] is False, 'Asset mount not read-only')
        require(mounts['/var/log/ibm-agent']['Name'] == deploy.VOLUME and mounts['/var/log/ibm-agent']['RW'], 'Log volume mismatch')
        return {'port': port, 'container_id': item['Id'], 'health': h}
    try:
        config = step('local_config', setup)
        port = config['port']
        before = step('metrics_before', lambda: metrics(port))
        def ui():
            for path in ('chat', 'chat-assets/chat.js', 'chat-assets/chat.css'):
                with open_local(port, path, timeout=5) as response:
                    require(response.code == 200 and bool(response.read()), f'UI asset failed: {path}')
            return {'assets': 3}
        step('ui_assets', ui)
        rows = [step('ask', lambda: normal_response(*get_json(port, 'ask', {'question': QUESTION}), known=True))]
        rows.append(step('sse', lambda: streaming(port)))
        def invalid():
            code, _ = get_json(port, 'ask', {'question': ''})
            require(code == 422, 'Invalid request not rejected')
            return {'http_status': code}
        step('validation', invalid)
        outside = step('outside_domain_diagnostic', lambda: normal_response(*get_json(port, 'ask', {'question': OUTSIDE})))
        rows.append(outside)
        report['outside_domain_review_required'] = outside['reason'] != 'model_refused'
        concurrent = step('concurrent_4', lambda: batch_summary(*batch(port, 4)))
        rows += concurrent['requests']
        if args.saturation:
            n = config['health']['queue_capacity'] + 2
            require(3 <= n <= 16, 'Unsafe burst size; use default queue capacity')
            rows += step('queue_saturation', lambda: batch_summary(*batch(port, n), saturation=True))['requests']
        else:
            report['checks']['queue_saturation'] = {'status': 'SKIP'}
        step('metrics_delta', lambda: check_metrics(before, metrics(port), rows, 1))
        step('request_logs', lambda: check_logs(rows))
        for name, enabled, check in [('worker_recovery', args.worker_recovery, worker_recovery), ('container_recovery', args.container_recovery, container_recovery)]:
            if enabled:
                step(name, lambda: check(port))
            else:
                report['checks'][name] = {'status': 'SKIP'}
        step('final_health', lambda: healthy(port))
        report['status'] = 'PASS_WITH_SKIPS' if any(v['status'] == 'SKIP' for v in report['checks'].values()) else 'PASS'
    except Exception as exc:
        report['status'] = 'FAIL'
        report['failure'] = str(exc)
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"{report['status']}: {output}", flush=True)
    return int(report['status'] == 'FAIL')


if __name__ == '__main__':
    raise SystemExit(main())
