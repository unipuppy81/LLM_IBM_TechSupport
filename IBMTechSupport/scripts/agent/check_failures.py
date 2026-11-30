"""Local Stage 6-4 fault checks. Run only against a dedicated test server.
queue: server AGENT_MAX_WAITING=1, AGENT_QUEUE_TIMEOUT=2.
timeout: server AGENT_CALL_TIMEOUT=0.001 (intentionally invalid for real inference).
recovery: explicit --kill-worker terminates the local model subprocess, NOT Uvicorn.
"""
from __future__ import annotations
import argparse
import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

URL = "http://127.0.0.1:8000"
QUESTION = "Does StoredIQ support TLS 1.2?"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=("queue", "timeout", "recovery"))
    parser.add_argument("--kill-worker", action="store_true", help="Explicitly allow local worker termination for recovery test")
    args = parser.parse_args()
    with httpx.Client(base_url=URL, timeout=httpx.Timeout(420, connect=5), trust_env=False) as client:
        def health():
            return client.get("/health").json()
        def wait_for(predicate, timeout=330):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                h = health()
                if predicate(h):
                    return h
                time.sleep(.05)
            raise RuntimeError("Health condition timed out")
        def ask():
            r = client.post("/ask", json={"question": QUESTION})
            return {"http_status": r.status_code, **r.json()}
        before = health()
        require(before["status"] == "ready" and not before["busy"] and before["queue_depth"] == 0,
                "Start with a ready, idle, dedicated test server")
        generation = before["worker_generation"]
        result = {"scenario": args.scenario, "health_before": before}
        if args.scenario == "queue":
            require(before["queue_capacity"] == 1 and before["queue_timeout_seconds"] == 2,
                    "Restart server with AGENT_MAX_WAITING=1 and AGENT_QUEUE_TIMEOUT=2")
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(ask)
                wait_for(lambda h: h["busy"], timeout=5)
                second = pool.submit(ask)
                wait_for(lambda h: h["queue_depth"] == 1, timeout=2)
                full = ask()
                expired = second.result(timeout=15)
                active = first.result(timeout=420)
            result.update(queue_full=full, queue_timeout=expired, active=active)
            require(full["http_status"] == 503 and full["reason"] == "queue_full", "Queue full not observed")
            require(expired["http_status"] == 504 and expired["reason"] == "queue_timeout" and expired["execution_seconds"] == 0,
                    "Queue timeout not observed; first request may have finished too quickly")
            require(active["http_status"] == 200, "Active request failed")
        elif args.scenario == "timeout":
            failed = ask()
            result["failed_request"] = failed
            require(failed["http_status"] == 504 and failed["reason"] == "timeout", "Expected execution timeout; verify AGENT_CALL_TIMEOUT")
            after = wait_for(lambda h: h["worker_generation"] > generation and h["status"] == "ready" or h["recovery_failed"])
            require(after["status"] == "ready", "Worker reload failed")
            # The deliberately tiny timeout still applies: do not send another question.
            result["note"] = "Restore default call timeout and restart before normal inference."
        else:
            require(args.kill_worker, "Recovery test requires --kill-worker; this deliberately stops the model subprocess")
            pid = before["worker_pid"]
            require(type(pid) is int and pid > 0 and pid != os.getpid(), "Invalid model worker PID")
            # Recheck immediately; do not kill if server has become busy or changed PID.
            current = health()
            require(current["worker_pid"] == pid and current["status"] == "ready" and not current["busy"] and current["queue_depth"] == 0,
                    "Worker changed or server no longer idle")
            os.kill(pid, signal.SIGTERM)
            after = wait_for(lambda h: h["worker_generation"] > generation and h["status"] == "ready" or h["recovery_failed"])
            require(after["status"] == "ready", "Worker reload failed")
            result["next_request"] = ask()
            require(result["next_request"]["http_status"] == 200 and result["next_request"]["normal_termination"], "Next request failed")
        result["health_after"] = health()
        result["passed"] = True
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
