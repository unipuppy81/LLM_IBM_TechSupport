"""API integration tests without CUDA; use the real Harness and fake model backend."""
import json
import threading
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
    def make_app(self, mode="answer"):
        worker = FakeProcess(mode)
        loads = []
        def factory(limits):
            loads.append(1)
            return worker
        return create_app(worker_factory=factory), worker, loads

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

    def test_busy_rejects_second_request(self):
        app, worker, _ = self.make_app("busy")
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(client.post, "/ask", json={"question": "first"})
            try:
                self.assertTrue(worker.started.wait(3))
                self.assertTrue(client.get("/health").json()["busy"])
                response = client.post("/ask", json={"question": "second"})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["reason"], "worker_busy")
            finally:
                worker.release.set()
            self.assertEqual(pending.result(timeout=5).status_code, 200)


if __name__ == "__main__":
    unittest.main()
