"""No-CUDA route tests; run with python -m unittest agent.test_chat_ui -v."""
import unittest
from fastapi.testclient import TestClient
from agent.serve_agent import create_app
from agent.serve_chat import attach_ui
from agent.test_serve_agent import FakeProcess


class ChatUITests(unittest.TestCase):
    def make_app(self, mode="answer"):
        worker = FakeProcess(mode)
        return attach_ui(create_app(worker_factory=lambda _: worker))

    def test_page_and_assets(self):
        with TestClient(self.make_app()) as client:
            for route in ("/", "/chat"):
                response = client.get(route)
                self.assertEqual(response.status_code, 200)
                self.assertIn('id="question"', response.text)
                self.assertIn("script-src 'self'", response.headers["content-security-policy"])
            self.assertEqual(client.get("/chat-assets/chat.js").status_code, 200)
            self.assertEqual(client.get("/chat-assets/chat.css").status_code, 200)
            self.assertEqual(client.get("/chat-assets/unknown").status_code, 404)

    def test_existing_api(self):
        with TestClient(self.make_app()) as client:
            self.assertEqual(client.get("/health").json()["optimize_reads"], False)
            self.assertEqual(client.post("/ask", json={"question": "TLS?"}).json()["reason"], "answered")
            response = client.post("/ask/stream", json={"question": "TLS?"})
            self.assertEqual(response.status_code, 200)
            self.assertLess(response.text.index("event: verification_completed"), response.text.index("event: final"))

    def test_refusal(self):
        with TestClient(self.make_app("refuse")) as client:
            response = client.post("/ask/stream", json={"question": "unknown"})
            self.assertIn('"reason": "model_refused"', response.text)

    def test_invalid_action(self):
        with TestClient(self.make_app("invalid")) as client:
            response = client.post("/ask/stream", json={"question": "unknown"})
            self.assertIn("event: error", response.text)
            self.assertIn('"reason": "invalid_action_limit"', response.text)

    def test_validation(self):
        with TestClient(self.make_app()) as client:
            self.assertEqual(client.post("/ask/stream", json={"question": " "}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
