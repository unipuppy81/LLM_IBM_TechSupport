"""Live SSE smoke test; start Uvicorn before running this script."""
from __future__ import annotations
import argparse
import json
import time

import httpx


def events(lines):
    kind, parts = None, []
    for line in lines:
        if not line:
            if kind is not None and parts:
                yield kind, json.loads("\n".join(parts))
            kind, parts = None, []
        elif line.startswith("event:"):
            kind = line[6:].lstrip()
        elif line.startswith("data:"):
            parts.append(line[5:].lstrip())
        # SSE comments (heartbeat) and id are not payloads.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--question", default="Does StoredIQ support TLS 1.2?")
    args = parser.parse_args()
    seen = []
    request_id = None
    started = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(180.0, connect=5.0)) as client:
        with client.stream("POST", args.url.rstrip("/") + "/ask/stream",
                           json={"question": args.question}) as response:
            if response.status_code != 200:
                print(response.read().decode("utf-8", errors="replace"), flush=True)
                return 1
            if not response.headers.get("content-type", "").startswith("text/event-stream"):
                raise RuntimeError("Expected SSE response")
            for kind, data in events(response.iter_lines()):
                if seen and seen[-1][0] in {"final", "error"}:
                    raise RuntimeError("Event after terminal event")
                if request_id is None:
                    request_id = data["request_id"]
                if data["request_id"] != request_id or data["seq"] != len(seen) + 1:
                    raise RuntimeError("Invalid event sequence or request ID")
                if kind not in {"final", "error"} and "answer" in data:
                    raise RuntimeError("Premature answer")
                elapsed = time.monotonic() - started
                print(f"[{elapsed:8.3f}s] {kind} {json.dumps(data, ensure_ascii=False)}", flush=True)
                seen.append((kind, data, elapsed))
    if not seen or seen[-1][0] not in {"final", "error"}:
        raise RuntimeError("Stream ended without terminal event")
    if [row[0] for row in seen[:2]] != ["queued", "started"]:
        raise RuntimeError("Unexpected initial event order")
    kind, terminal, elapsed = seen[-1]
    verified = any(k == "verification_completed" and d.get("passed") is True for k, d, _ in seen[:-1])
    if terminal.get("reason") == "answered" and not verified:
        raise RuntimeError("Answer without verification success event")
    print(json.dumps({"event_count": len(seen), "first_event_seconds": seen[0][2],
                      "total_seconds": elapsed, "reason": terminal.get("reason"),
                      "normal_termination": terminal.get("normal_termination"),
                      "verified_before_answer": verified, "terminal_event": kind}, indent=2), flush=True)
    return 0 if kind == "final" and terminal.get("normal_termination") else 1


if __name__ == "__main__":
    raise SystemExit(main())
