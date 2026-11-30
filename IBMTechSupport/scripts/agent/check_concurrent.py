"""Stage 6-2 live concurrency smoke test. Start Uvicorn separately first."""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--question", default="Does StoredIQ support TLS 1.2?")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    base = args.url.rstrip("/")
    with httpx.Client(timeout=5) as health_client:
        initial = health_client.get(base + "/health")
        initial.raise_for_status()
        before = initial.json()
        if before["busy"] or before["queue_depth"]:
            raise SystemExit("Server is not idle. Finish other requests first.")
        gate = threading.Barrier(args.concurrency + 1, timeout=30)

        def request(number):
            with httpx.Client(timeout=args.timeout, trust_env=False) as client:
                gate.wait()
                started = time.monotonic()
                try:
                    r = client.post(base + "/ask", json={"question": args.question})
                    data = r.json()
                    return {"client_number": number, "http_status": r.status_code,
                            "request_id": data.get("request_id"), "reason": data.get("reason"),
                            "normal_termination": data.get("normal_termination"),
                            "queue_seconds": data.get("queue_seconds"),
                            "execution_seconds": data.get("execution_seconds"),
                            "server_seconds": data.get("seconds"),
                            "client_seconds": time.monotonic() - started}
                except (httpx.HTTPError, ValueError) as exc:
                    return {"client_number": number, "error": str(exc),
                            "client_seconds": time.monotonic() - started}

        peak = 0
        health_errors = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            pending = [pool.submit(request, i + 1) for i in range(args.concurrency)]
            gate.wait()
            started = time.monotonic()
            while not all(f.done() for f in pending):
                try:
                    h = health_client.get(base + "/health")
                    h.raise_for_status()
                    peak = max(peak, h.json()["queue_depth"])
                except (httpx.HTTPError, ValueError, KeyError):
                    health_errors += 1
                time.sleep(0.1)
            results = [f.result() for f in pending]
            elapsed = time.monotonic() - started
        after_response = health_client.get(base + "/health")
        after = after_response.json()
    ids = [r.get("request_id") for r in results]
    success = all(r.get("http_status") == 200 and r.get("normal_termination") is True
                  and isinstance(r.get("queue_seconds"), (float, int))
                  and isinstance(r.get("execution_seconds"), (float, int)) for r in results)
    unique_ids = all(ids) and len(set(ids)) == len(ids)
    idle_after = after_response.status_code == 200 and not after["busy"] and after["queue_depth"] == 0
    report = {"concurrency": args.concurrency, "requests": results,
              "observed_peak_queue_depth": peak, "health_poll_errors": health_errors,
              "batch_seconds": elapsed, "unique_request_ids": bool(unique_ids),
              "all_normal_termination": success, "idle_after": idle_after,
              "health_before": before, "health_after": after,
              "note": "HTTP success includes model refusal; no answer correctness scoring. Peak queue depth is sampled."}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not (success and unique_ids and idle_after):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
