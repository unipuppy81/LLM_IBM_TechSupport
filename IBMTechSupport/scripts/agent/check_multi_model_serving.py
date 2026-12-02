"""Step 9-6: live, local versioned serving smoke test (no training or asset writes).
Run against the existing agent.multi_model_chat Uvicorn process, while idle.
Three inference requests: V1 -> default V2 -> V1. Requires only Python stdlib.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

QUESTION = 'Does StoredIQ support TLS 1.2?'
ABSTAIN = 'INSUFFICIENT_INFORMATION'
NLI_THRESHOLD = 0.0003734179772436619
APP_THRESHOLD = 0.29709747433662415
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def request(base, path, body=None, *, stream=False, timeout=660):
    headers = {'Accept': 'text/event-stream' if stream else 'application/json'}
    data = None
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    return OPENER.open(urllib.request.Request(base + path, data=data, headers=headers), timeout=timeout)


def get_json(base, path):
    with request(base, path, timeout=10) as response:
        require(response.status == 200, f'{path}: unexpected status')
        return json.load(response)


def expect_422(base, path, body):
    try:
        with request(base, path, body, timeout=15):
            raise RuntimeError(f'{path}: accepted invalid input')
    except urllib.error.HTTPError as exc:
        with exc:
            require(exc.code == 422, f'{path}: expected 422, got {exc.code}')


def sse_events(lines):
    kind, fields, wire_id = 'message', [], None
    for raw in lines:
        line = raw.decode('utf-8').rstrip('\r\n')
        if not line:
            if fields:
                yield kind, json.loads('\n'.join(fields)), wire_id
            kind, fields, wire_id = 'message', [], None
        elif not line.startswith(':'):
            field, _, value = line.partition(':')
            value = value.removeprefix(' ')
            if field == 'event':
                kind = value
            elif field == 'data':
                fields.append(value)
            elif field == 'id':
                wire_id = value
    require(not fields, 'Incomplete SSE event at EOF')


def score_ok(value, threshold):
    return type(value) in (int, float) and math.isfinite(value) and threshold <= value <= 1


def validate_stream(events, expected):
    request_id, seq, terminal, verified = None, 0, None, False
    for kind, data, wire_id in events:
        require(terminal is None, 'Event after terminal response')
        seq += 1
        require(data.get('version') == expected, 'Wrong response version')
        require(type(data.get('seq')) is int and data['seq'] == seq and wire_id == str(seq), 'SSE sequence mismatch')
        rid = data.get('request_id')
        require(isinstance(rid, str) and bool(rid) and (request_id is None or request_id == rid), 'SSE request ID mismatch')
        request_id = rid
        if kind == 'verification_started':
            verified = False
        elif kind == 'verification_completed':
            verified = data.get('passed') is True
        if kind == 'error':
            raise RuntimeError(f'{expected}: terminal error {data.get("reason")}')
        if kind == 'final':
            require(data.get('http_status') == 200 and data.get('normal_termination') is True, 'Abnormal termination')
            require(data.get('reason') == 'answered', f'{expected}: known smoke-test question was not answered')
            answer, sources = data.get('answer'), data.get('sources')
            require(isinstance(answer, str) and answer.strip() and answer != ABSTAIN, 'Missing final answer')
            require(isinstance(sources, list) and sources and all(isinstance(s, dict) and isinstance(s.get('filename'), str) and s['filename'] and isinstance(s.get('chunk_id'), str) and s['chunk_id'] for s in sources), 'Missing source metadata')
            if expected == 'v1':
                require(verified, 'V1 verification event missing or failed')
            else:
                stats = data.get('stats', {})
                require(score_ok(stats.get('grounding'), NLI_THRESHOLD) and score_ok(stats.get('applicability_yes'), APP_THRESHOLD), 'V2 verifier threshold failure')
                require(len(sources) <= 3 and stats.get('selected_chunks') == len(sources), 'V2 source count mismatch')
            terminal = data
        else:
            require('answer' not in data and 'candidate_answer' not in data, 'Answer leaked before final event')
    require(terminal is not None, 'Missing terminal event')
    return terminal


def health(base, active=None):
    d = get_json(base, '/health')
    require(d.get('status') == 'ready' and d.get('router_ready') is True and d.get('default_version') == 'v2', 'Router not ready')
    if active is not None:
        require(d.get('active_version') == active and d.get('worker_alive') is True, f'{active}: active worker mismatch')
    require(d.get('busy') is False and d.get('queue_depth') == 0, 'Server is busy; run this test alone')
    require(type(d.get('worker_failures')) is int, 'Missing worker failure counter')
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')
    uri = urlsplit(base)
    require(uri.scheme == 'http' and uri.hostname in ('127.0.0.1', 'localhost') and not uri.username and not uri.password and not uri.path and not uri.query and not uri.fragment, 'Use a local HTTP server URL only')
    initial = health(base)
    models = get_json(base, '/models')
    require(models.get('default') == 'v2' and set(models.get('models', {})) == {'v1', 'v2'}, 'Unexpected model registry')
    print('PASS model registry and default', flush=True)
    with request(base, '/chat', timeout=10) as response:
        require(response.status == 200 and 'text/html' in response.headers.get('Content-Type', '') and b'chat_workspace.js' in response.read(), 'Versioned UI is not served')
    print('PASS versioned chat UI', flush=True)
    for path in ('/ask', '/ask/stream'):
        expect_422(base, path, {'question': QUESTION, 'version': 'invalid'})
        expect_422(base, path, {'question': '   ', 'version': 'v2'})
    print('PASS invalid version and empty question rejected', flush=True)
    ids = set()
    for version, body in [('v1', {'question': QUESTION, 'version': 'v1'}),
                          ('v2', {'question': QUESTION}),
                          ('v1', {'question': QUESTION, 'version': 'v1'})]:
        print(f'Test {version} (default selection)' if 'version' not in body else f'Test {version}', flush=True)
        started = time.monotonic()
        with request(base, '/ask/stream', body, stream=True) as response:
            require(response.status == 200 and response.headers.get('Content-Type', '').startswith('text/event-stream'), 'Expected SSE response')
            d = validate_stream(sse_events(response), version)
        require(d['request_id'] not in ids, 'Repeated request ID')
        ids.add(d['request_id'])
        status = health(base, version)
        require(status['worker_failures'] == initial['worker_failures'], 'Worker failure count increased')
        print(f'PASS {version}: answer + verifier + SSE + worker ({time.monotonic()-started:.2f}s)', flush=True)
    print('Integration smoke test: PASS (V1 -> default V2 -> V1)', flush=True)
    print('Scope: live protocol and switching only; not a new accuracy benchmark or load test.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError, TypeError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
