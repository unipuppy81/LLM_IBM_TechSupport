"""Stage 6-5 model-free regression tests for read choices and benchmark arithmetic."""
import json
import unittest
from agent.agent_tool_calling import (Harness, Limits, optimized_action_state, unread_ranges, compose_action)
from agent.benchmark_serving import percentile, summarize

class OptimizationTests(unittest.TestCase):
    def test_full_read_excluded(self):
        found = {"a": {"text": "abc"}, "b": {"text": "def"}}
        ev = {"e1": {"chunk_id": "a", "start": 0, "end": 3, "text": "abc"}}
        state = optimized_action_state(found, ev, 3, set(), 100)
        self.assertEqual(state["available_chunk_ids"], ["b"])
        self.assertEqual(state["read_ranges"], {"b": ["0:3"]})
        state = optimized_action_state({"a": found["a"]}, ev, 3, set(), 100)
        self.assertNotIn("read_document", state["allowed_actions"])
        self.assertIn("final", state["allowed_actions"])
        self.assertIn("search", state["allowed_actions"])

    def test_partial_and_budget(self):
        found = {"a": {"text": "x" * 5000}}
        ev = {"e1": {"chunk_id": "a", "start": 0, "end": 1000, "text": "x" * 1000}}
        self.assertEqual(unread_ranges(found, ev, 1200), {"a": ["1000:1000", "1000:1200"]})
        state = optimized_action_state(found, ev, 2, set(), 1000)
        self.assertNotIn("read_document", state["allowed_actions"])

    def test_disjoint_gaps(self):
        found = {"a": {"text": "x" * 12}}
        ev = {"e1": {"chunk_id": "a", "start": 4, "end": 8, "text": "xxxx"}}
        self.assertEqual(unread_ranges(found, ev, 20), {"a": ["0:4", "8:4"]})

    def test_failed_exact_range_excluded(self):
        found = {"a": {"text": "abc"}}
        seen = {json.dumps(["read_document", {"chunk_id": "a", "offset": 0, "max_chars": 3}], sort_keys=True)}
        self.assertNotIn("read_document", optimized_action_state(found, {}, 2, seen, 100)["allowed_actions"])

    def test_compose_uses_range(self):
        state = optimized_action_state({"a": {"text": "abc"}}, {}, 2, set(), 100)
        choices = {"action": "read_document", "chunk_id": "a", "read_range": "0:3"}
        act = compose_action({"state": state, "history": []}, lambda f,*_: choices[f], lambda *_: "")
        self.assertEqual(act["arguments"]["max_chars"], 3)

    def test_end_to_end_and_state_isolation(self):
        class Backend:
            def call(self, op, data, timeout):
                if op == "search":
                    return [{"chunk_id": "a", "filename": "x", "text": "abc"}]
                if op == "verify":
                    return {"passed": True}
                st = data["state"]
                if st["phase"] == "initial":
                    act = {"type":"tool_call", "name":"search", "arguments":{"query":"x", "strategy":"hybrid", "top_k":1}}
                elif "read_document" in st["allowed_actions"]:
                    act = {"type":"tool_call", "name":"read_document", "arguments":{"chunk_id":"a", "offset":0, "max_chars":3}}
                else:
                    act = {"type":"final", "answer":"abc", "evidence_ids":["e1"]}
                return {"raw":json.dumps(act), "finish_reason":"eos"}
        h = Harness(Backend(), optimize_reads=True)
        for q in ("first", "second"):
            result = h.run(q)
            self.assertEqual(result["reason"], "answered")
            self.assertEqual(result["stats"]["controller_calls"], 3)
            self.assertEqual(result["stats"].get("repeated_calls",0), 0)
            self.assertEqual(result["stats"]["verification_calls"], 1)

    def test_percentile_and_failures(self):
        self.assertAlmostEqual(percentile([1,2,3,4],.95), 3.85)
        rows = [{"http_status":200,"normal_termination":True,"reason":"answered","client_seconds":4,
                 "queue_seconds":1,"execution_seconds":3,"server_seconds":4,"stats":{"tool_requests":3,"repeated_calls":1}},
                {"http_status":503,"reason":"queue_full","client_seconds":.1}]
        result = summarize(rows, 4)
        self.assertEqual(result["normal_termination_pct"],50)
        self.assertEqual(result["client_normal_seconds"]["p95"],4)
        self.assertAlmostEqual(result["repeated_call_pct"],100/3)

if __name__ == "__main__":
    unittest.main()
