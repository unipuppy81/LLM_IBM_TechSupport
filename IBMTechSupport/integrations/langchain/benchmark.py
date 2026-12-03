"""Native V2와 LangChain RAG의 실제 GPU 실행 결과 및 시간을 비교한다."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from .model import load_runtime
from .pipeline import run_langchain_rag


def compare_results(native: dict, langchain: dict) -> dict:
    fields = ("version", "answer", "reason", "normal_termination", "sources")
    matches = {key: native[key] == langchain[key] for key in fields}

    for key in ("selected_chunks", "input_tokens"):
        matches[key] = native["stats"][key] == langchain["stats"][key]

    for key in ("grounding", "applicability_yes"):
        left = native["stats"][key]
        right = langchain["stats"][key]
        if left is None or right is None:
            matches[key] = left is right
        else:
            matches[key] = math.isclose(left, right, rel_tol=1e-5, abs_tol=1e-6)

    return {"match": all(matches.values()), "fields": matches}


def run_once(run, question: str) -> dict:
    start = time.perf_counter()
    result = run(question)
    return {"wall_seconds": time.perf_counter() - start, "result": result}


def summarize(runs: list[dict]) -> dict:
    wall = [run["wall_seconds"] for run in runs]
    generation = [run["result"]["stats"]["generation_seconds"] for run in runs]
    return {
        "runs": len(runs),
        "mean_seconds": statistics.mean(wall),
        "median_seconds": statistics.median(wall),
        "mean_generation_seconds": statistics.mean(generation),
        "answered": sum(run["result"]["reason"] == "answered" for run in runs),
    }


def benchmark(questions: list[str], repeat: int, warmup: bool) -> dict:
    runtime = load_runtime()
    backends = {"native": runtime.run_qlora_rag, "langchain": run_langchain_rag}
    records = []
    runs = {name: [] for name in backends}

    # Optional warm-up runs are excluded from the measurements.
    if warmup:
        for run in backends.values():
            run(questions[0])

    for iteration in range(repeat):
        for question in questions:
            # Alternate execution order to reduce systematic first-run bias.
            order = ("native", "langchain") if len(records) % 2 == 0 else ("langchain", "native")
            pair = {}
            for name in order:
                print(f"[Run {len(records) + 1}] {name}", flush=True)
                pair[name] = run_once(backends[name], question)
                runs[name].append(pair[name])

            comparison = compare_results(pair["native"]["result"], pair["langchain"]["result"])
            records.append({
                "question": question,
                "iteration": iteration + 1,
                "order": list(order),
                **pair,
                "comparison": comparison,
            })

    summary = {name: summarize(values) for name, values in runs.items()}
    native_seconds = summary["native"]["mean_seconds"]
    langchain_seconds = summary["langchain"]["mean_seconds"]
    return {
        "pairs": len(records),
        "matching_pairs": sum(row["comparison"]["match"] for row in records),
        "warmup": warmup,
        "summary": summary,
        "langchain_minus_native_seconds": langchain_seconds - native_seconds,
        "langchain_overhead_percent": (langchain_seconds / native_seconds - 1) * 100,
        "records": records,
    }


def self_test() -> None:
    from copy import deepcopy

    native = {
        "version": "v2",
        "answer": "Example answer.",
        "reason": "answered",
        "normal_termination": True,
        "sources": [{"chunk_id": "a", "filename": "a.txt"}],
        "stats": {
            "selected_chunks": 1,
            "input_tokens": 100,
            "generation_seconds": 1.0,
            "grounding": 0.5,
            "applicability_yes": 0.9,
            "seconds": 2.0,
        },
    }
    other = deepcopy(native)
    other["stats"]["seconds"] = 3.0
    other["stats"]["generation_seconds"] = 1.5
    assert compare_results(native, other)["match"]
    other["answer"] = "Different answer."
    assert not compare_results(native, other)["match"]
    other["answer"] = native["answer"]
    other["stats"]["grounding"] = None
    assert not compare_results(native, other)["match"]
    stats = summarize([{"wall_seconds": 2.0, "result": native}])
    assert stats["mean_seconds"] == 2.0
    assert stats["answered"] == 1
    print("LangChain Benchmark Self Test: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question", action="append", help="May be specified multiple times")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if any(not question.strip() or len(question) > 6000 for question in args.question):
        parser.error("Each question must contain 1 to 6000 characters")

    report = benchmark(args.question, args.repeat, args.warmup)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report: {args.output}")

    print("\n[Native vs LangChain]")
    print(f"{'Backend':<12} {'Mean(s)':>10} {'Median(s)':>10} {'Gen(s)':>10} {'Answered':>10}")
    for name, stats in report["summary"].items():
        print(
            f"{name:<12} {stats['mean_seconds']:>10.3f} "
            f"{stats['median_seconds']:>10.3f} {stats['mean_generation_seconds']:>10.3f} "
            f"{stats['answered']:>4}/{stats['runs']:<5}"
        )
    print(f"Matching Pairs: {report['matching_pairs']}/{report['pairs']}")
    print(f"LangChain Time Difference: {report['langchain_minus_native_seconds']:+.3f}s")
    print(f"LangChain Relative Difference: {report['langchain_overhead_percent']:+.2f}%")
    for row in report["records"]:
        if not row["comparison"]["match"]:
            mismatches = [key for key, match in row["comparison"]["fields"].items() if not match]
            print(f"Mismatch: {row['question']} (run {row['iteration']}): {', '.join(mismatches)}")


if __name__ == "__main__":
    main()
