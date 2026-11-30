"""Local serving telemetry; never record question, answer, evidence or prompt text."""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
from logging.handlers import RotatingFileHandler
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def gpu_sample():
    """Device-wide NVIDIA metrics, not model-process VRAM; no CUDA context."""
    exe = shutil.which('nvidia-smi')
    if not exe and Path('/usr/lib/wsl/lib/nvidia-smi').is_file():
        exe = '/usr/lib/wsl/lib/nvidia-smi'
    if not exe:
        return {'available': False, 'reason': 'nvidia_smi_not_found', 'devices': []}
    try:
        result = subprocess.run([exe, '--query-gpu=index,name,utilization.gpu,memory.used,memory.total',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                timeout=3, check=True)
        import csv
        def number(value):
            try:
                n = float(value.strip())
                return n if math.isfinite(n) and n >= 0 else None
            except ValueError:
                return None
        devices = []
        for row in csv.reader(result.stdout.splitlines()):
            if len(row) != 5:
                continue
            idx, name, util, used, total = (x.strip() for x in row)
            devices.append({'index': idx, 'name': name, 'utilization_percent': number(util),
                            'memory_used_mib': number(used), 'memory_total_mib': number(total)})
        return {'available': bool(devices), 'reason': None if devices else 'no_devices', 'devices': devices}
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return {'available': False, 'reason': 'nvidia_smi_failed', 'devices': []}


class StrictRotatingHandler(RotatingFileHandler):
    def handleError(self, record):
        # Do not emit potentially sensitive fallback records or report a false success.
        raise OSError('telemetry log write failed')


class Monitor:
    def __init__(self, log_dir, *, max_bytes=5 * 1024 * 1024, backups=3,
                 window=1000, gpu_interval=5.0, sample_gpu=gpu_sample):
        if max_bytes < 1 or backups < 1 or window < 1 or not math.isfinite(gpu_interval) or gpu_interval <= 0:
            raise ValueError('invalid monitoring configuration')
        self.log_dir = Path(log_dir)
        self.max_bytes, self.backups = max_bytes, backups
        self.window, self.gpu_interval, self.sample_gpu = window, gpu_interval, sample_gpu
        self.handler = None
        self.reset()

    def reset(self):
        self.run_id = uuid4().hex
        self.started = time.monotonic()
        self.total = self.normal = self.errors = self.rejected = self.validation = self.log_errors = 0
        self.statuses, self.reasons = Counter(), Counter()
        self.samples = deque(maxlen=self.window)
        self.gpu = {'available': False, 'reason': 'not_sampled', 'devices': [], 'sampled_at': None}
        self.gpu_monotonic = None

    def start(self):
        self.reset()
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.handler = StrictRotatingHandler(self.log_dir / 'agent.jsonl', maxBytes=self.max_bytes,
                                                backupCount=self.backups, encoding='utf-8')
            self.handler.setFormatter(logging.Formatter('%(message)s'))
        except OSError:
            self.log_errors += 1
        self.event('server_starting')

    def close(self):
        if self.handler is not None:
            self.handler.close()
            self.handler = None

    def event(self, event, **fields):
        if self.handler is None:
            self.log_errors += 1
            return
        try:
            msg = json.dumps({'timestamp': utc_now(), 'run_id': self.run_id, 'event': event, **fields},
                             ensure_ascii=False, allow_nan=False)
            record = logging.LogRecord('agent.monitoring', logging.INFO, '', 0, msg, (), None)
            self.handler.handle(record)
        except (OSError, ValueError, TypeError):
            self.log_errors += 1

    def request(self, *, request_id, status, reason, normal, queue, execution, elapsed):
        self.total += 1
        self.normal += int(normal)
        self.errors += int(status >= 500)
        self.rejected += int(400 <= status < 500)
        self.statuses[str(status)] += 1
        self.reasons[reason] += 1
        if elapsed is not None:
            self.samples.append((queue, execution, elapsed))
        self.event('request_completed', request_id=request_id, http_status=status, reason=reason,
                   normal_termination=normal, queue_seconds=queue, execution_seconds=execution,
                   seconds=elapsed)

    async def poll_gpu(self):
        while True:
            try:
                sample = await asyncio.to_thread(self.sample_gpu)
            except Exception:
                sample = {'available': False, 'reason': 'sampling_failed', 'devices': []}
            self.gpu = {**sample, 'sampled_at': utc_now()}
            self.gpu_monotonic = time.monotonic()
            self.event('gpu_sample', **self.gpu)
            await asyncio.sleep(self.gpu_interval)

    def snapshot(self):
        elapsed = max(0, time.monotonic() - self.started)
        def pct(n):
            return n * 100 / self.total if self.total else None
        def summarize(values):
            values = sorted(values)
            if not values:
                return {'mean': None, 'p50': None, 'p95': None}
            return {'mean': sum(values) / len(values),
                    'p50': values[math.ceil(len(values) * .50) - 1],
                    'p95': values[math.ceil(len(values) * .95) - 1]}
        return {'run_id': self.run_id, 'uptime_seconds': elapsed, 'requests_total': self.total,
                'normal_termination_total': self.normal, 'normal_termination_pct': pct(self.normal),
                'server_errors_total': self.errors, 'server_error_pct': pct(self.errors),
                'client_rejections_total': self.rejected, 'validation_errors_total': self.validation,
                'status_counts': dict(self.statuses), 'reason_counts': dict(self.reasons),
                'requests_per_second_since_start': self.total / elapsed if elapsed else None,
                'latency_sample_count': len(self.samples), 'latency_window': self.window,
                'latency_seconds': {name: summarize([r[i] for r in self.samples])
                                    for i, name in enumerate(('queue', 'execution', 'total'))},
                'gpu': {**self.gpu, 'age_seconds': None if self.gpu_monotonic is None else time.monotonic() - self.gpu_monotonic},
                'log_errors_total': self.log_errors, 'log_open': self.handler is not None}


def monitor_from_env():
    path = os.getenv('AGENT_LOG_DIR')
    if not path:
        return None
    return Monitor(path, max_bytes=int(os.getenv('AGENT_LOG_MAX_BYTES', 5 * 1024 * 1024)),
                   backups=int(os.getenv('AGENT_LOG_BACKUPS', 3)),
                   gpu_interval=float(os.getenv('AGENT_GPU_SAMPLE_SECONDS', 5)))
