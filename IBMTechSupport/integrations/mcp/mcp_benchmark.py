"""Native / LangGraph / MCP Agent 실행 비교. 답변 품질은 진단용으로만 기록한다."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import multiprocessing as mp
import statistics
import time
from pathlib import Path

BACKENDS = ("native", "langgraph", "mcp")
QUESTION = "Does StoredIQ support TLS 1.2?"


def summarize(rows):
    if not rows:
        raise ValueError("No benchmark records")
    return {
        "runs": len(rows),
        "mean_seconds": statistics.mean(r["wall_seconds"] for r in rows),
        "median_seconds": statistics.median(r["wall_seconds"] for r in rows),
        "normal": sum(r["normal_termination"] is True for r in rows),
        "answered": sum(r["reason"] == "answered" for r in rows),
        "refused": sum(r["reason"] == "model_refused" for r in rows),
        "mean_controller_calls": statistics.mean(r["controller_calls"] for r in rows),
        "mean_tool_calls": statistics.mean(r["tool_calls"] for r in rows),
        "mean_tool_executions": statistics.mean(r["tool_executions"] for r in rows),
        "mean_repeated_calls": statistics.mean(r["repeated_calls"] for r in rows),
    }


def record(question, result, elapsed):
    stats = result["stats"]
    calls = stats.get("tool_calls", stats.get("tool_requests"))
    if calls is None:
        raise ValueError("Missing tool call counter")
    counters = {"controller_calls": stats["controller_calls"], "tool_calls": calls,
                "tool_executions": stats["tool_executions"], "repeated_calls": stats["repeated_calls"]}
    if any(type(x) is not int or x < 0 for x in counters.values()):
        raise ValueError("Invalid operation counter")
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid duration")
    return {"question": question, "wall_seconds": elapsed, **counters,
            "reason": result["reason"], "normal_termination": result["normal_termination"],
            "answer": result["answer"],
            "sources": [s.get("filename") for s in result["sources"]]}


async def measure(name, runner, questions, repeat, warmup):
    if warmup:
        print(f"[{name}] warmup", flush=True)
        await runner(questions[0])
    rows = []
    for iteration in range(repeat):
        for question in questions:
            print(f"[{name}] run {iteration + 1}: {question}", flush=True)
            start = time.perf_counter()
            result = await runner(question)
            row = record(question, result, time.perf_counter() - start)
            rows.append(row)
            print(f"  {row['reason']} / {row['wall_seconds']:.3f}s / tools {row['tool_executions']}/{row['tool_calls']}", flush=True)
    return rows


async def benchmark(questions, repeat, warmup):
    # 두 GPU 모델 워커가 동시에 상주하지 않도록 기존 Agent를 먼저 측정하고 종료한다.
    from ..langgraph.graph_state import ROOT, load_native_controller
    from ..langgraph.graph_pipeline import run_agent as run_graph
    from .mcp_pipeline import ModelWorker, run_agent as run_mcp
    from .mcp_harness import HarnessLimits

    native = load_native_controller()
    limits = native.Limits()
    report = {"questions": questions, "repeat": repeat, "warmup": warmup,
              "startup_seconds": {}, "records": {}, "summary": {},
              "limitations": ["Fixed backend order; not a controlled latency experiment.",
                              "Model startup excluded from request timings; MCP session and search startup included.",
                              "Different controller implementations; not isolated MCP protocol overhead.",
                              "Answer quality is not scored or used as a pass condition."]}
    start = time.perf_counter()
    worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
    report["startup_seconds"]["native_and_langgraph"] = time.perf_counter() - start
    try:
        async def native_runner(q):
            return native.Harness(worker, limits, optimize_reads=False).run(q)

        async def graph_runner(q):
            return run_graph(q, worker, limits, native=native)

        for name, runner in (("native", native_runner), ("langgraph", graph_runner)):
            report["records"][name] = await measure(name, runner, questions, repeat, warmup)
    finally:
        worker.close()

    worker = ModelWorker()
    try:
        start = time.perf_counter()
        await worker.start()
        report["startup_seconds"]["mcp"] = time.perf_counter() - start
        async def mcp_runner(q):
            return await run_mcp(q, worker, limits=HarnessLimits())

        report["records"]["mcp"] = await measure("mcp", mcp_runner, questions, repeat, warmup)
    finally:
        worker.close()
    report["summary"] = {name: summarize(rows) for name, rows in report["records"].items()}
    return report


async def self_test():
    def fixture(calls_key):
        return {"reason": "answered", "normal_termination": True, "answer": "Example.",
                "sources": [{"filename": "example.txt"}], "stats": {
                    "controller_calls": 4, calls_key: 3, "tool_executions": 2, "repeated_calls": 1}}
    count = 0
    async def runner(question):
        nonlocal count
        count += 1
        return fixture("tool_requests")
    rows = await measure("fixture", runner, ["q1", "q2"], 2, True)
    assert count == 5 and len(rows) == 4
    row = record("q", fixture("tool_calls"), 1.0)
    assert row["tool_calls"] == 3
    summary = summarize(rows + [row])
    assert summary["normal"] == 5 and summary["mean_repeated_calls"] == 1
    refused = {**fixture("tool_calls"), "reason": "model_refused", "answer": "INSUFFICIENT_INFORMATION", "sources": []}
    assert summarize([record("q", refused, 1.0)])["refused"] == 1
    print("MCP Agent Benchmark Self Test: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question", action="append")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        asyncio.run(self_test())
        return 0
    if args.repeat < 1 or any(not q.strip() or len(q) > 6000 for q in args.question):
        parser.error("Expected positive repeat and nonempty questions up to 6000 characters")
    report = asyncio.run(benchmark(args.question, args.repeat, args.warmup))
    print("\n[Native / LangGraph / MCP Agent]")
    print(f"{'Backend':<12} {'Mean(s)':>9} {'Median(s)':>10} {'Normal':>9} {'Answered':>9} {'Plan':>7} {'Calls':>7} {'Tools':>7} {'Repeat':>7}")
    for name, row in report["summary"].items():
        print(f"{name:<12} {row['mean_seconds']:9.3f} {row['median_seconds']:10.3f} "
              f"{row['normal']:>4}/{row['runs']:<4} {row['answered']:>4}/{row['runs']:<4} "
              f"{row['mean_controller_calls']:7.2f} {row['mean_tool_calls']:7.2f} "
              f"{row['mean_tool_executions']:7.2f} {row['mean_repeated_calls']:7.2f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Report: {args.output}")
    print("Benchmark complete. Answer quality not evaluated.")
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
