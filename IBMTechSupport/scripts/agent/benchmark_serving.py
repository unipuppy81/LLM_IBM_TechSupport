"""Stage 6-5 closed-loop HTTP benchmark. Start the local server separately."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time

import httpx


def percentile(values, p):
    """Linear interpolation, equivalent to the common type-7 quantile."""
    if not values:
        return None
    x = sorted(values)
    pos = (len(x) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return x[lo] + (x[hi] - x[lo]) * (pos - lo)


def distribution(values):
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "p50": percentile(values, .5), "p95": percentile(values, .95)}


def ratio(n, d):
    return 100 * n / d if d else None


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class GpuMonitor:
    """Sample total framebuffer memory per GPU, not PyTorch allocator peaks."""
    def __init__(self, interval=0.5):
        self.interval = interval
        self.exe = shutil.which("nvidia-smi")
        if not self.exe:
            candidate = Path(r"C:\Windows\System32\nvidia-smi.exe")
            if candidate.is_file():
                self.exe = str(candidate)
        self.samples, self.errors = [], []
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        if not self.exe:
            return
        try:
            out = subprocess.run([self.exe, "--query-gpu=index,uuid,name,memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                 timeout=5, check=True)
            import csv
            rows = []
            for row in csv.reader(out.stdout.splitlines(), skipinitialspace=True):
                index, uuid, name, used, total = row
                rows.append({"index": int(index), "uuid": uuid, "name": name,
                             "used_mib": int(used), "total_mib": int(total)})
            if not rows:
                raise ValueError("nvidia-smi returned no GPU rows")
            self.samples.append({"at_monotonic": time.monotonic(), "gpus": rows})
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.errors.append(str(exc))

    def start(self):
        self.sample()  # idle, model already resident
        if self.exe:
            def loop():
                while not self.stop_event.wait(self.interval):
                    self.sample()
            self.thread = threading.Thread(target=loop, daemon=True)
            self.thread.start()

    def finish(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()
        self.sample()
        devices = {}
        for sample in self.samples:
            for gpu in sample["gpus"]:
                d = devices.setdefault(gpu["uuid"], {"index": gpu["index"], "name": gpu["name"],
                    "total_mib": gpu["total_mib"], "first_used_mib": gpu["used_mib"], "values": []})
                d["values"].append(gpu["used_mib"])
        for d in devices.values():
            values = d.pop("values")
            d.update(sample_count=len(values), sampled_peak_used_mib=max(values),
                     sampled_peak_minus_first_mib=max(values) - values[0], last_used_mib=values[-1])
        return {"available": bool(devices), "devices": devices, "samples": self.samples,
                "errors": self.errors or ([] if self.exe else ["nvidia-smi not found"]),
                "scope": "whole GPU memory; includes other processes; sampled, not exact allocator peak"}


def summarize(rows, elapsed):
    counts = Counter()
    normal = [r for r in rows if r.get("http_status") == 200 and r.get("normal_termination") is True]
    answered = [r for r in normal if r.get("reason") == "answered"]
    for r in rows:
        counts.update(r.get("stats") or {})
    # Successful/normal requests measured separately so fast failures do not hide latency.
    return {"requests": len(rows), "normal": len(normal), "answered": len(answered),
            "normal_termination_pct": ratio(len(normal), len(rows)),
            "reason_counts": dict(Counter(r.get("reason", "transport_error") for r in rows)),
            "http_status_counts": dict(Counter(str(r.get("http_status", "transport_error")) for r in rows)),
            "wall_seconds": elapsed, "completed_requests_per_second": len(rows) / elapsed,
            "normal_requests_per_second": len(normal) / elapsed,
            "answered_requests_per_second": len(answered) / elapsed,
            "client_all_seconds": distribution([r["client_seconds"] for r in rows]),
            "client_normal_seconds": distribution([r["client_seconds"] for r in normal]),
            "queue_normal_seconds": distribution([r["queue_seconds"] for r in normal if number(r.get("queue_seconds"))]),
            "execution_normal_seconds": distribution([r["execution_seconds"] for r in normal if number(r.get("execution_seconds"))]),
            "server_normal_seconds": distribution([r["server_seconds"] for r in normal if number(r.get("server_seconds"))]),
            "stats": dict(counts), "repeated_call_pct": ratio(counts["repeated_calls"], counts["tool_requests"]),
            "tool_execution_success_pct": ratio(counts["tool_successes"], counts["tool_executions"]),
            "stats_available_requests": sum(isinstance(r.get("stats"), dict) for r in rows)}


def compare(before, after):
    for key in ("workload_sha256", "requests_per_level", "concurrencies", "warmup", "timeout", "gpu_interval"):
        if before[key] != after[key]:
            raise ValueError("Incomparable benchmark setting: " + key)
    if before["policy"] != "baseline" or after["policy"] != "optimized":
        raise ValueError("Comparison requires baseline then optimized")
    for key in ("queue_capacity", "queue_timeout_seconds"):
        if before["health_before"].get(key) != after["health_before"].get(key):
            raise ValueError("Incomparable server setting: " + key)
    report = {}
    for level, new in after["levels"].items():
        old = before["levels"][level]
        x, y = old["summary"], new["summary"]
        paired = list(zip(old["rows"], new["rows"], strict=True))
        if any(a["question_id"] != b["question_id"] for a, b in paired):
            raise ValueError("Question order mismatch")
        report[level] = {"baseline": {k: x[k] for k in ("normal_termination_pct", "answered", "normal_requests_per_second", "repeated_call_pct", "client_normal_seconds", "queue_normal_seconds")},
                         "optimized": {k: y[k] for k in ("normal_termination_pct", "answered", "normal_requests_per_second", "repeated_call_pct", "client_normal_seconds", "queue_normal_seconds")},
                         "termination_transitions": dict(Counter(f'{a.get("reason")} -> {b.get("reason")}' for a,b in paired)),
                         "both_answered": sum(a.get("reason") == b.get("reason") == "answered" for a,b in paired),
                         "changed_answer_when_both_answered": sum(a.get("reason") == b.get("reason") == "answered" and a.get("answer") != b.get("answer") for a,b in paired),
                         "gpu_sampled_peaks_mib": {"baseline": {u:d["sampled_peak_used_mib"] for u,d in old["gpu"]["devices"].items()}, "optimized": {u:d["sampled_peak_used_mib"] for u,d in new["gpu"]["devices"].items()}}}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--requests", type=int, default=12, help="Total requests per concurrency, multiple of 4")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--gpu-interval", type=float, default=.5)
    p.add_argument("--policy", choices=("baseline", "optimized"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="Compare this optimized run with a baseline report")
    args = p.parse_args()
    if args.requests <= 0 or args.requests % 4 or args.limit <= 0 or args.warmup < 0 or not all(math.isfinite(x) and x > 0 for x in (args.timeout, args.gpu_interval)):
        p.error("requests must be a positive multiple of 4; limit positive; warmup nonnegative; timeouts positive")
    if args.output.exists():
        p.error("Output already exists; choose a new file")
    if args.baseline and args.policy != "optimized":
        p.error("--baseline requires --policy optimized")
    raw = args.dataset.read_bytes()
    records = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(records, list) or not records:
        p.error("Dataset must contain a nonempty JSON array")
    selected = [{"id": str(r["id"]), "question": r["question"]} for r in records[:args.limit]]
    if not all(isinstance(r["question"], str) and r["question"].strip() for r in selected):
        p.error("Invalid dataset question")
    workload = [selected[i % len(selected)] for i in range(args.requests)]
    workload_hash = hashlib.sha256(json.dumps(workload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    base = args.url.rstrip("/")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=5, trust_env=False) as health_client:
        def health():
            res = health_client.get(base + "/health")
            res.raise_for_status()
            h = res.json()
            if h.get("optimize_reads") is not (args.policy == "optimized"):
                raise RuntimeError("Server optimization flag does not match --policy")
            return h
        def idle():
            h = health()
            if h["busy"] or h["queue_depth"]:
                raise RuntimeError("Server is not idle; finish other requests first")
            return h
        before = idle()
        if before["queue_capacity"] < 4 or before["queue_timeout_seconds"] < 120:
            raise RuntimeError("Restore normal queue settings before benchmarking")
        def request(client, record, index, barrier=None):
            if barrier is not None:
                barrier.wait(timeout=30)
            start = time.monotonic()
            row = {"index": index, "question_id": record["id"]}
            try:
                res = client.post(base + "/ask", json={"question": record["question"]})
                data = res.json()
                row.update(http_status=res.status_code, request_id=data.get("request_id"),
                           reason=data.get("reason"), normal_termination=data.get("normal_termination"),
                           answer=data.get("answer"), sources=data.get("sources"), stats=data.get("stats"),
                           queue_seconds=data.get("queue_seconds"), execution_seconds=data.get("execution_seconds"),
                           server_seconds=data.get("seconds"))
            except (httpx.HTTPError, ValueError, AttributeError) as exc:
                row.update(reason="transport_error", error=str(exc))
            row["client_seconds"] = time.monotonic() - start
            return row
        with httpx.Client(timeout=args.timeout, trust_env=False) as client:
            warmup_record = {"id": "warmup_stored_iq", "question": "Does StoredIQ support TLS 1.2?"}
            warmup_rows = [request(client, warmup_record, i) for i in range(args.warmup)]
        if any(r.get("http_status") != 200 for r in warmup_rows):
            raise RuntimeError("Warmup failed: " + json.dumps(warmup_rows))
        idle()
        report = {"policy": args.policy, "dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(raw).hexdigest(),
                  "workload_sha256": workload_hash, "workload": workload, "requests_per_level": args.requests,
                  "concurrencies": [1,2,4], "warmup": args.warmup, "warmup_rows": warmup_rows, "timeout": args.timeout,
                  "gpu_interval": args.gpu_interval, "health_before": before, "levels": {},
                  "notes": ["Closed-loop synchronized bursts; same ordered question workload for every concurrency.",
                            "p95 is a descriptive small-sample estimate, not SLA evidence.",
                            "Normal includes refusal; answered is not a correctness score.",
                            "Stats on failed requests may be absent; duplicate rate covers available stats only.",
                            "GPU memory is device-wide sampled framebuffer memory, not exact model memory."]}
        # Keep partial results if a later level is interrupted.
        def save():
            temp = args.output.with_suffix(args.output.suffix + ".tmp")
            temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temp.replace(args.output)
        for concurrency in (1,2,4):
            level_before = idle()
            monitor = GpuMonitor(args.gpu_interval)
            rows = []
            monitor.start()
            try:
                started = time.monotonic()
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    # One client per request, synchronized dispatch; no shared mutable client state.
                    def run(record, idx, barrier):
                        with httpx.Client(timeout=args.timeout, trust_env=False) as client:
                            return request(client, record, idx, barrier)
                    for offset in range(0, len(workload), concurrency):
                        barrier = threading.Barrier(concurrency)
                        futures = [pool.submit(run, workload[i], i, barrier) for i in range(offset, offset+concurrency)]
                        rows.extend(f.result() for f in futures)
                elapsed = time.monotonic() - started
            finally:
                gpu = monitor.finish()
            level_after = idle()
            report["levels"][str(concurrency)] = {"summary": summarize(rows, elapsed), "rows": rows, "gpu": gpu,
                 "health_before": level_before, "health_after": level_after,
                 "worker_restarted": level_before["worker_generation"] != level_after["worker_generation"]}
            save()
            print(json.dumps({"concurrency": concurrency, **report["levels"][str(concurrency)]["summary"],
                              "gpu_peaks_mib": {u:d["sampled_peak_used_mib"] for u,d in gpu["devices"].items()}}, indent=2), flush=True)
        report["health_after"] = idle()
        if args.baseline:
            report["comparison"] = compare(json.loads(args.baseline.read_text(encoding="utf-8")), report)
            print(json.dumps({"comparison": report["comparison"]}, indent=2), flush=True)
        save()


if __name__ == "__main__":
    main()
