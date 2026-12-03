"""Native, LangChain, LangGraph Agent의 실행 결과와 처리 시간을 비교한다.

세 실행기가 같은 모델 프로세스와 실행 제한을 공유하도록 구성한다.
모델 시작 및 워밍업 시간은 측정에서 제외하고 실행 순서를 순환한다.
응답 일치율은 기술 정답률이 아니며, GPU 메모리는 이 파일에서 측정하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from itertools import combinations
from pathlib import Path

from ..langchain.agent_benchmark import compare, normalize, summarize

BACKENDS = ("native", "langchain", "langgraph")
# 여섯 조합을 모두 실행하면 각 실행기가 첫째, 둘째, 셋째 위치에 두 번씩 등장한다.
ORDERS = (
    ("native", "langchain", "langgraph"),
    ("native", "langgraph", "langchain"),
    ("langchain", "langgraph", "native"),
    ("langchain", "native", "langgraph"),
    ("langgraph", "native", "langchain"),
    ("langgraph", "langchain", "native"),
)
PAIRS = tuple(combinations(BACKENDS, 2))


def benchmark(questions, repeat, warmup, runners, ensure_worker=lambda: None):
    """같은 질문의 세 실행 결과를 한 그룹으로 묶어 비교한다."""
    if not questions or repeat < 1 or set(runners) != set(BACKENDS):
        raise ValueError("Expected questions, positive repeat and all three backends")
    runs = {name: [] for name in BACKENDS}
    records = []
    if warmup:
        for name in BACKENDS:
            ensure_worker()
            print(f"[Warmup] {name}", flush=True)
            runners[name](questions[0])

    for iteration in range(repeat):
        for question in questions:
            order = ORDERS[len(records) % len(ORDERS)]
            group = {}
            for name in order:
                ensure_worker()
                print(f"[Group {len(records) + 1}] {name}: {question}", flush=True)
                start = time.perf_counter()
                result = runners[name](question)
                elapsed = time.perf_counter() - start
                row = {"wall_seconds": elapsed, "result": normalize(result)}
                group[name] = row
                runs[name].append(row)
            comparisons = {
                f"{a}:{b}": compare(group[a]["result"], group[b]["result"])
                for a, b in PAIRS
            }
            records.append({"question": question, "iteration": iteration + 1,
                            "order": list(order), "runs": group, "comparisons": comparisons})

    summary = {name: summarize(rows) for name, rows in runs.items()}
    pair_summary = {}
    for a, b in PAIRS:
        key = f"{a}:{b}"
        results = [row["comparisons"][key] for row in records]
        first = summary[a]["mean_seconds"]
        second = summary[b]["mean_seconds"]
        pair_summary[key] = {
            "matching_responses": sum(row["response_match"] for row in results),
            "matching_counters": sum(all(row["counter_matches"].values()) for row in results),
            "time_difference_seconds": second - first,
            "relative_difference_percent": (second / first - 1) * 100 if first > 0 else None,
        }
    return {
        "groups": len(records), "warmup": warmup, "summary": summary,
        "pair_summary": pair_summary,
        "all_matching_response_groups": sum(
            all(c["response_match"] for c in row["comparisons"].values()) for row in records),
        "all_matching_counter_groups": sum(
            all(all(c["counter_matches"].values()) for c in row["comparisons"].values())
            for row in records),
        "records": records,
    }


def self_test():
    """모의 결과를 사용해 순서 균형, 일치 판정 및 통계 집계를 검사한다."""
    from copy import deepcopy
    from contextlib import redirect_stdout
    from io import StringIO

    scores = {"passed": True, "grounding": 0.9,
              "applicability": {"YES": 0.95, "NO": 0.03, "UNCERTAIN": 0.02}}
    base = {"answer": "Example.", "reason": "answered", "normal_termination": True,
            "sources": [{"evidence_id": "e1", "chunk_id": "c1"}],
            "verification": scores, "stats": {"controller_calls": 3, "tool_executions": 2},
            "seconds": 1.0}
    native = deepcopy(base)
    native["trace"] = [{"verification": native.pop("verification")}]
    runners = {"native": lambda q: deepcopy(native),
               "langchain": lambda q: deepcopy(base), "langgraph": lambda q: deepcopy(base)}
    with redirect_stdout(StringIO()):
        report = benchmark(["q1", "q2"], 3, True, runners)
    assert report["groups"] == report["all_matching_response_groups"] == 6
    assert report["all_matching_counter_groups"] == 6
    assert len({tuple(r["order"]) for r in report["records"]}) == 6
    for question in ("q1", "q2"):
        for pos in range(3):
            assert {r["order"][pos] for r in report["records"] if r["question"] == question} == set(BACKENDS)
    assert all(r["runs"] == 6 and r["answered"] == 6 for r in report["summary"].values())
    changed = deepcopy(base)
    changed["answer"] = "Different."
    changed["stats"]["repeated_calls"] = 1
    runners["langgraph"] = lambda q: deepcopy(changed)
    with redirect_stdout(StringIO()):
        report = benchmark(["q1"], 1, False, runners)
    assert report["all_matching_response_groups"] == 0
    assert report["all_matching_counter_groups"] == 0
    assert report["pair_summary"]["native:langchain"]["matching_responses"] == 1
    assert report["pair_summary"]["native:langgraph"]["matching_responses"] == 0
    assert report["pair_summary"]["langchain:langgraph"]["matching_counters"] == 0
    print("LangGraph Agent Benchmark Self Test: OK")


def main():
    """실행 옵션을 처리하고 세 Agent가 공유하는 모델 프로세스를 관리한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question", action="append")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.repeat < 1 or any(not q.strip() or len(q) > 6000 for q in args.question):
        parser.error("Expected positive repeat and nonempty questions of at most 6000 characters")

    from .graph_state import ROOT, load_native_controller
    from .graph_pipeline import run_agent as run_graph
    from ..langchain.agent_pipeline import run_agent as run_chain

    native = load_native_controller()
    limits = native.Limits()
    worker = None
    restarts = 0
    startup_seconds = []

    def ensure_worker():
        nonlocal worker, restarts
        if worker is not None and worker.alive and worker.process.is_alive():
            return
        if worker is not None:
            worker.close()
            restarts += 1
        start = time.perf_counter()
        worker = native.ModelProcess(ROOT, False, limits.startup_timeout)
        startup_seconds.append(time.perf_counter() - start)

    try:
        report = benchmark(args.question, args.repeat, args.warmup, {
            "native": lambda q: native.Harness(worker, limits, optimize_reads=False).run(q),
            "langchain": lambda q: run_chain(q, worker, limits),
            "langgraph": lambda q: run_graph(q, worker, limits, native=native),
        }, ensure_worker)
    finally:
        if worker is not None:
            worker.close()

    report["worker_restarts"] = restarts
    report["model_startup_seconds_excluded"] = startup_seconds
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Report: {args.output}")

    print("\n[Native vs LangChain vs LangGraph Agent]")
    print(f"{'Backend':<12} {'Mean(s)':>9} {'Median(s)':>10} {'Answered':>10} {'Normal':>9} {'Calls':>7} {'Tools':>7} {'Repeat':>7}")
    for name, row in report["summary"].items():
        stats = row["mean_counters"]
        print(f"{name:<12} {row['mean_seconds']:>9.3f} {row['median_seconds']:>10.3f} "
              f"{row['answered']:>4}/{row['runs']:<5} {row['normal']:>3}/{row['runs']:<5} "
              f"{stats['controller_calls']:>7.2f} {stats['tool_executions']:>7.2f} {stats['repeated_calls']:>7.2f}")
    count = report["groups"]
    for name, row in report["pair_summary"].items():
        print(f"{name}: response {row['matching_responses']}/{count}, counters {row['matching_counters']}/{count}, "
              f"time difference {row['time_difference_seconds']:+.3f}s", end="")
        relative = row["relative_difference_percent"]
        print(f" ({relative:+.2f}%)" if relative is not None else "")
    print(f"All Matching Response Groups: {report['all_matching_response_groups']}/{count}")
    print(f"All Matching Counter Groups: {report['all_matching_counter_groups']}/{count}")
    print(f"Worker Restarts: {restarts}")
    for row in report["records"]:
        for name, result in row["comparisons"].items():
            mismatches = [key for key, equal in {**result["fields"], **result["counter_matches"]}.items() if not equal]
            if mismatches:
                print(f"Mismatch (run {row['iteration']}, {name}): {row['question']}: {', '.join(mismatches)}")
    print("Response agreement is not an accuracy evaluation.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
