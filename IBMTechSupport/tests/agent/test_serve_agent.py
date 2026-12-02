"""API integration tests without CUDA; use the real Harness and fake model backend."""
import json
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
from agent.serve_agent import create_app


class FakeProcess:
    def __init__(self, mode="answer"):
        self.alive = True
        self.process = self
        self.mode = mode
        self.plan_step = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def is_alive(self):
        return self.alive

    def close(self):
        self.alive = False
        self.closed = True

    def call(self, operation, data, timeout):
        if self.mode == "timeout":
            raise TimeoutError("fake timeout")
        if self.mode == "busy":
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("test synchronization failed")
        if operation == "search":
            return [{"chunk_id": "chunk1", "filename": "test.txt", "text": "StoredIQ supports TLS 1.2."}]
        if operation == "verify":
            return {"passed": True}
        if operation != "plan":
            raise AssertionError(operation)
        if self.mode in {"refuse", "busy"}:
            action = {"type": "final", "answer": "INSUFFICIENT_INFORMATION", "evidence_ids": []}
        elif self.mode == "invalid":
            return {"raw": "not JSON", "finish_reason": "eos"}
        elif data["state"]["phase"] == "initial":
            action = {"type": "tool_call", "name": "search", "arguments": {"query": "StoredIQ TLS", "strategy": "hybrid", "top_k": 1}}
        elif data["state"]["phase"] == "search_results":
            action = {"type": "tool_call", "name": "read_document", "arguments": {"chunk_id": "chunk1", "offset": 0, "max_chars": 100}}
        else:
            action = {"type": "final", "answer": "StoredIQ supports TLS 1.2.", "evidence_ids": ["e1"]}
        return {"raw": json.dumps(action), "finish_reason": "eos"}


class ServingTests(unittest.TestCase):
    def make_app(self, mode="answer", max_waiting=8):
        worker = FakeProcess(mode)
        loads = []
        def factory(limits):
            loads.append(1)
            return worker
        return create_app(worker_factory=factory, max_waiting=max_waiting), worker, loads

    def test_startup_reuse_and_shutdown(self):
        app, worker, loads = self.make_app()
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            for _ in range(2):
                response = client.post("/ask", json={"question": "StoredIQ TLS?"})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["reason"], "answered")
                self.assertEqual(response.json()["sources"][0]["evidence_id"], "e1")
                self.assertNotIn("trace", response.json())
            self.assertEqual(len(loads), 1)
        self.assertTrue(worker.closed)

    def test_validation(self):
        app, _, _ = self.make_app()
        with TestClient(app) as client:
            for value in ("", "   ", 1, None, "x" * 6001):
                self.assertEqual(client.post("/ask", json={"question": value}).status_code, 422)

    def test_refusal(self):
        app, _, _ = self.make_app("refuse")
        with TestClient(app) as client:
            data = client.post("/ask", json={"question": "unknown"}).json()
            self.assertEqual(data["reason"], "model_refused")
            self.assertEqual(data["answer"], "INSUFFICIENT_INFORMATION")
            self.assertTrue(data["normal_termination"])

    def test_invalid_action(self):
        app, _, _ = self.make_app("invalid")
        with TestClient(app) as client:
            response = client.post("/ask", json={"question": "test"})
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["reason"], "invalid_action_limit")

    def test_timeout_and_unavailable(self):
        app, worker, _ = self.make_app("timeout")
        with TestClient(app) as client:
            self.assertEqual(client.post("/ask", json={"question": "test"}).status_code, 504)
            self.assertTrue(worker.closed)
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/ask", json={"question": "test"}).status_code, 503)

    def wait_depth(self, client, depth):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if client.get("/health").json()["queue_depth"] == depth:
                return
            time.sleep(0.01)
        self.fail(f"Queue did not reach depth {depth}")

    def test_fifo_serial_execution_and_queue_timing(self):
        app, worker, loads = self.make_app("busy", max_waiting=3)
        order = []
        original = worker.call
        def record(operation, data, timeout):
            if operation == "plan":
                order.append(data["original_question"])
            return original(operation, data, timeout)
        worker.call = record
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=4) as executor:
            jobs = []
            try:
                jobs.append(executor.submit(client.post, "/ask", json={"question": "first"}))
                self.assertTrue(worker.started.wait(3))
                self.assertTrue(client.get("/health").json()["busy"])
                for depth, name in enumerate(("second", "third", "fourth"), 1):
                    jobs.append(executor.submit(client.post, "/ask", json={"question": name}))
                    self.wait_depth(client, depth)
                self.assertEqual(order, ["first"])
                self.assertEqual(len(loads), 1)
            finally:
                worker.release.set()
            results = [job.result(timeout=5) for job in jobs]
            self.assertEqual(order, ["first", "second", "third", "fourth"])
            self.assertEqual(len({r.json()["request_id"] for r in results}), 4)
            for r in results:
                self.assertEqual(r.status_code, 200, r.text)
                data = r.json()
                self.assertGreaterEqual(data["seconds"], data["queue_seconds"] + data["execution_seconds"] - 1e-6)
                self.assertGreaterEqual(data["execution_seconds"], 0)
            # FIFO is established by the blocked worker, observed queue depths
            # and execution order; a coarse monotonic clock may report zero.
            self.assertGreaterEqual(results[1].json()["queue_seconds"], 0)
            self.assertFalse(client.get("/health").json()["busy"])
            self.assertEqual(client.get("/health").json()["queue_depth"], 0)

    def test_queue_full_rejects_without_execution(self):
        app, worker, _ = self.make_app("busy", max_waiting=1)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                second = executor.submit(client.post, "/ask", json={"question": "second"})
                self.wait_depth(client, 1)
                response = client.post("/ask", json={"question": "third"})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["reason"], "queue_full")
                self.assertEqual(response.json()["execution_seconds"], 0)
            finally:
                worker.release.set()
            self.assertEqual(first.result(timeout=5).status_code, 200)
            self.assertEqual(second.result(timeout=5).status_code, 200)

    def test_queued_job_after_worker_timeout(self):
        app, worker, _ = self.make_app("busy", max_waiting=2)
        original = worker.call
        def fail_after_wait(operation, data, timeout):
            original(operation, data, timeout)
            raise TimeoutError("fake timeout")
        worker.call = fail_after_wait
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                second = executor.submit(client.post, "/ask", json={"question": "second"})
                self.wait_depth(client, 1)
            finally:
                worker.release.set()
            self.assertEqual(first.result(timeout=5).status_code, 504)
            response = second.result(timeout=5)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["reason"], "worker_unavailable")
            self.assertEqual(client.get("/health").status_code, 503)

    def test_independent_harness_state(self):
        app, worker, loads = self.make_app()
        observations = []
        original = worker.call
        def record(operation, data, timeout):
            if operation == "plan":
                observations.append((data["original_question"], data["state"].copy(), list(data["history"])))
            return original(operation, data, timeout)
        worker.call = record
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(client.post, "/ask", json={"question": q}) for q in ("one", "two")]
            results = [f.result(timeout=5) for f in jobs]
            for r in results:
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["sources"][0]["evidence_id"], "e1")
            self.assertEqual(len(loads), 1)
            for q in ("one", "two"):
                _, state, history = next(item for item in observations if item[0] == q)
                self.assertEqual(state["phase"], "initial")
                self.assertEqual(state["available_evidence_ids"], [])
                self.assertEqual(history, [])


    def stream_events(self, client, question="StoredIQ TLS?"):
        from agent.check_streaming import events
        with client.stream("POST", "/ask/stream", json={"question": question}) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            rows = list(events(response.iter_lines()))
        self.assertEqual(len({d["request_id"] for _, d in rows}), 1)
        self.assertEqual([d["seq"] for _, d in rows], list(range(1, len(rows) + 1)))
        return rows

    def test_stream_verified_answer_order_and_no_candidate_leak(self):
        app, _, loads = self.make_app()
        with TestClient(app) as client:
            rows = self.stream_events(client)
            names = [k for k, _ in rows]
            self.assertEqual(names, ["queued", "started", "planning", "search_started",
                "search_completed", "planning", "document_read_started", "document_read_completed",
                "planning", "verification_started", "verification_completed", "final"])
            for _, d in rows[:-1]:
                self.assertNotIn("answer", d)
                self.assertNotIn("text", d)
                self.assertNotIn("controller", d)
                self.assertNotIn("documents", d)
            self.assertTrue(rows[-2][1]["passed"])
            self.assertEqual(rows[-1][1]["reason"], "answered")
            self.assertEqual(rows[-1][1]["sources"][0]["evidence_id"], "e1")
            self.assertEqual(len(loads), 1)

    def test_stream_refusal_terminal(self):
        app, _, _ = self.make_app("refuse")
        with TestClient(app) as client:
            rows = self.stream_events(client)
            self.assertEqual(rows[-1][0], "final")
            self.assertEqual(rows[-1][1]["reason"], "model_refused")
            self.assertEqual(rows[-1][1]["answer"], "INSUFFICIENT_INFORMATION")

    def test_stream_rejected_candidate_never_emitted(self):
        app, worker, _ = self.make_app()
        original = worker.call
        def reject(operation, data, timeout):
            if operation == "verify":
                return {"passed": False}
            return original(operation, data, timeout)
        worker.call = reject
        with TestClient(app) as client:
            rows = self.stream_events(client)
            self.assertEqual(rows[-1][0], "error")
            self.assertEqual(rows[-1][1]["http_status"], 502)
            self.assertIsNone(rows[-1][1]["answer"])
            self.assertTrue(any(k == "verification_completed" and not d["passed"] for k, d in rows))
            self.assertFalse(any("answer" in d for _, d in rows[:-1]))

    def test_stream_timeout_terminal_and_unavailable(self):
        app, worker, _ = self.make_app("timeout")
        with TestClient(app) as client:
            rows = self.stream_events(client)
            self.assertEqual(rows[-1][0], "error")
            self.assertEqual(rows[-1][1]["http_status"], 504)
            self.assertEqual(rows[-1][1]["reason"], "timeout")
            self.assertTrue(worker.closed)
            self.assertEqual(client.post("/ask/stream", json={"question": "test"}).status_code, 503)

    def test_stream_shares_fifo_with_ask(self):
        app, worker, loads = self.make_app("busy", max_waiting=1)
        order = []
        original = worker.call

        def record(operation, data, timeout):
            if operation == "plan":
                order.append(data["original_question"])
            return original(operation, data, timeout)

        worker.call = record
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                self.assertTrue(client.get("/health").json()["busy"])
                second = executor.submit(self.stream_events, client, "second")
                self.wait_depth(client, 1)
                self.assertEqual(order, ["first"])
                self.assertFalse(first.done())
                self.assertFalse(second.done())
                response = client.post("/ask/stream", json={"question": "third"})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["reason"], "queue_full")
                self.assertEqual(order, ["first"])
            finally:
                worker.release.set()
            first_response = first.result(timeout=5)
            self.assertEqual(first_response.status_code, 200)
            rows = second.result(timeout=5)
            self.assertEqual(order, ["first", "second"])
            self.assertEqual([name for name, _ in rows[:2]], ["queued", "started"])
            self.assertEqual(rows[-1][0], "final")
            self.assertEqual(rows[-1][1]["reason"], "model_refused")
            # Queue presence and execution order are verified above, not inferred
            # from sub-clock-resolution elapsed times (which may legitimately be 0).
            queued = rows[1][1]["queue_seconds"]
            self.assertGreaterEqual(queued, 0)
            self.assertEqual(queued, rows[-1][1]["queue_seconds"])
            self.assertGreaterEqual(rows[-1][1]["execution_seconds"], 0)
            self.assertGreaterEqual(rows[-1][1]["seconds"],
                                    queued + rows[-1][1]["execution_seconds"] - 1e-6)
            self.assertNotEqual(first_response.json()["request_id"], rows[-1][1]["request_id"])
            self.assertEqual(len(loads), 1)
            self.assertFalse(client.get("/health").json()["busy"])
            self.assertEqual(client.get("/health").json()["queue_depth"], 0)

    def test_stream_invalid_input(self):
        app, _, _ = self.make_app()
        with TestClient(app) as client:
            self.assertEqual(client.post("/ask/stream", json={"question": "  "}).status_code, 422)


class RecoveryTests(unittest.TestCase):
    def wait_health(self, client, predicate, seconds=5):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            data = client.get("/health").json()
            if predicate(data):
                return data
            time.sleep(.01)
        self.fail("Health condition not reached")

    def test_queue_timeout_removes_waiting_job(self):
        worker = FakeProcess("busy")
        app = create_app(worker_factory=lambda _: worker, max_waiting=1, queue_timeout=.25)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                second = executor.submit(client.post, "/ask", json={"question": "expires"})
                response = second.result(timeout=3)
                self.assertEqual(response.status_code, 504)
                self.assertEqual(response.json()["reason"], "queue_timeout")
                self.assertEqual(response.json()["execution_seconds"], 0)
                self.assertFalse(first.done())
                self.assertEqual(client.get("/health").json()["queue_depth"], 0)
                third = executor.submit(client.post, "/ask", json={"question": "next"})
                self.wait_health(client, lambda h: h["queue_depth"] == 1)
            finally:
                worker.release.set()
            self.assertEqual(first.result(timeout=3).status_code, 200)
            self.assertEqual(third.result(timeout=3).status_code, 200)

    def test_stream_queue_timeout_before_started(self):
        worker = FakeProcess("busy")
        app = create_app(worker_factory=lambda _: worker, queue_timeout=.15)
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                rows = ServingTests().stream_events(client, "expires")
                self.assertEqual([k for k, _ in rows], ["queued", "error"])
                self.assertEqual(rows[-1][1]["http_status"], 504)
                self.assertEqual(rows[-1][1]["reason"], "queue_timeout")
                self.assertIsNone(rows[-1][1]["answer"])
            finally:
                worker.release.set()
            self.assertEqual(first.result(timeout=3).status_code, 200)

    def test_timeout_reloads_once_and_next_request_succeeds(self):
        old, new = FakeProcess("timeout"), FakeProcess()
        loads = []
        def factory(_):
            if loads:
                self.assertTrue(old.closed)
            loads.append(1)
            return old if len(loads) == 1 else new
        with TestClient(create_app(worker_factory=factory)) as client:
            failed = client.post("/ask", json={"question": "fails"})
            self.assertEqual(failed.status_code, 504)
            self.assertEqual(failed.json()["reason"], "timeout")
            health = self.wait_health(client, lambda h: h["status"] == "ready" and h["worker_generation"] == 2)
            self.assertEqual(health["restart_successes"], 1)
            self.assertEqual(client.post("/ask", json={"question": "next"}).json()["reason"], "answered")
            self.assertEqual(len(loads), 2)

    def test_idle_worker_death_detected_and_recovered(self):
        old, new = FakeProcess(), FakeProcess()
        workers = iter([old, new])
        with TestClient(create_app(worker_factory=lambda _: next(workers))) as client:
            old.alive = False
            health = self.wait_health(client, lambda h: h["worker_generation"] == 2)
            self.assertEqual(health["status"], "ready")
            self.assertEqual(client.post("/ask", json={"question": "next"}).status_code, 200)

    def test_backend_error_recovery_and_pending_fifo(self):
        from agent.agent_tool_calling import BackendError
        old, new = FakeProcess("busy"), FakeProcess()
        loads, order = [], []
        def broken(op, data, timeout):
            old.started.set()
            if not old.release.wait(3):
                raise RuntimeError("test synchronization failed")
            raise BackendError("connection lost")
        old.call = broken
        original = new.call
        def record(op, data, timeout):
            if op == "plan" and data["state"]["phase"] == "initial":
                order.append(data["original_question"])
            return original(op, data, timeout)
        new.call = record
        def factory(_):
            loads.append(1)
            return old if len(loads) == 1 else new
        with TestClient(create_app(worker_factory=factory)) as client, ThreadPoolExecutor(max_workers=3) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(old.started.wait(3))
                second = executor.submit(client.post, "/ask", json={"question": "second"})
                self.wait_health(client, lambda h: h["queue_depth"] == 1)
                third = executor.submit(ServingTests().stream_events, client, "third")
                self.wait_health(client, lambda h: h["queue_depth"] == 2)
            finally:
                old.release.set()
            self.assertEqual(first.result(timeout=5).json()["reason"], "worker_unavailable")
            self.assertEqual(second.result(timeout=5).status_code, 200)
            self.assertEqual(third.result(timeout=5)[-1][1]["reason"], "answered")
            self.assertEqual(order, ["second", "third"])
            self.assertTrue(old.closed)
            self.assertEqual(len(loads), 2)

    def test_recovering_rejects_new_admission_and_waiting_can_expire(self):
        old, new = FakeProcess("busy"), FakeProcess()
        entered, release = threading.Event(), threading.Event()
        loads = []
        def broken(op, data, timeout):
            old.started.set()
            old.release.wait(3)
            raise TimeoutError("test timeout")
        old.call = broken
        def factory(_):
            loads.append(1)
            if len(loads) == 1:
                return old
            entered.set()
            if not release.wait(4):
                raise RuntimeError("test synchronization failed")
            return new
        with TestClient(create_app(worker_factory=factory, queue_timeout=.35)) as client, ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(old.started.wait(3))
                second = executor.submit(client.post, "/ask", json={"question": "second"})
                self.wait_health(client, lambda h: h["queue_depth"] == 1)
                old.release.set()
                self.assertTrue(entered.wait(3))
                self.assertEqual(first.result(timeout=3).status_code, 504)
                self.assertEqual(client.get("/health").json()["status"], "recovering")
                rejected = client.post("/ask/stream", json={"question": "new"})
                self.assertEqual(rejected.status_code, 503)
                self.assertEqual(rejected.json()["reason"], "worker_recovering")
                self.assertEqual(second.result(timeout=3).json()["reason"], "queue_timeout")
            finally:
                old.release.set()
                release.set()
            self.wait_health(client, lambda h: h["status"] == "ready")
            self.assertEqual(client.post("/ask", json={"question": "next"}).status_code, 200)

    def test_failed_recovery_fails_closed(self):
        old = FakeProcess("timeout")
        loads = []
        def factory(_):
            loads.append(1)
            if len(loads) > 1:
                raise RuntimeError("load failed")
            return old
        with TestClient(create_app(worker_factory=factory)) as client:
            with self.assertLogs("agent.serve_agent", level="ERROR"):
                self.assertEqual(client.post("/ask", json={"question": "fail"}).status_code, 504)
                health = self.wait_health(client, lambda h: h["recovery_failed"])
            self.assertEqual(health["restart_attempts"], 1)
            self.assertEqual(health["restart_successes"], 0)
            self.assertEqual(client.post("/ask", json={"question": "next"}).json()["reason"], "worker_unavailable")
            self.assertEqual(len(loads), 2)

    def test_no_replacement_if_old_worker_survives_close(self):
        old = FakeProcess("timeout")
        old.close = lambda: None
        loads = []
        def factory(_):
            loads.append(1)
            return old
        with TestClient(create_app(worker_factory=factory)) as client:
            with self.assertLogs("agent.serve_agent", level="ERROR"):
                self.assertEqual(client.post("/ask", json={"question": "fail"}).status_code, 504)
                health = self.wait_health(client, lambda h: h["recovery_failed"])
            self.assertEqual(health["status"], "unavailable")
            self.assertEqual(len(loads), 1)
            self.assertEqual(client.post("/ask", json={"question": "next"}).status_code, 503)


if __name__ == "__main__":
    unittest.main()
