"""기존 V1 Harness와 LangChain Agent의 실행 결과 및 처리 시간을 비교한다.

동일한 모델 작업 프로세스와 실행 제한을 사용하고 질문별 상태는 초기화한다.
모델 로딩 및 선택적 워밍업은 측정에서 제외하며 반복별 실행 순서를 교차한다.
응답 일치 여부는 기술 정답률을 의미하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import statistics
import time
from pathlib import Path

COUNTERS = (
    "controller_calls", "tool_requests", "tool_executions", "tool_successes",
    "repeated_calls", "verification_calls", "verification_rejections",
    "invalid_actions", "timeouts",
)


def accepted_verification(result):
    """승인된 최종 응답의 검증 점수만 추출한다."""
    if result["reason"] != "answered":
        return None
    if result.get("verification") is not None:
        return result["verification"]
    for event in reversed(result.get("trace", [])):
        verification = event.get("verification")
        if verification and verification.get("passed") is True:
            return verification
    return None


def normalize(result):
    """두 실행기의 반환 형식을 공통 비교 형식으로 변환한다."""
    return {
        "answer": result["answer"],
        "reason": result["reason"],
        "normal_termination": result["normal_termination"],
        "sources": result["sources"],
        "verification": accepted_verification(result),
        "stats": {key: result["stats"].get(key, 0) for key in COUNTERS},
        "seconds": result["seconds"],
    }


def compare(left, right):
    """응답, 출처, 검증 점수 및 실행 통계의 일치 여부를 비교한다."""
    fields = {key: left[key] == right[key] for key in (
        "answer", "reason", "normal_termination", "sources",
    )}
    a, b = left["verification"], right["verification"]
    if a is None or b is None:
        # 승인 응답이라면 검증 결과 누락을 일치로 처리하지 않는다.
        fields["verification"] = a is b and left["reason"] != "answered" and right["reason"] != "answered"
    else:
        def close(x, y):
            return math.isclose(x, y, rel_tol=1e-5, abs_tol=1e-6)

        fields["verification"] = (
            a["passed"] == b["passed"]
            and close(a["grounding"], b["grounding"])
            and all(close(a["applicability"][key], b["applicability"][key])
                    for key in ("YES", "NO", "UNCERTAIN"))
        )
    return {
        "response_match": all(fields.values()),
        "fields": fields,
        "counter_matches": {key: left["stats"][key] == right["stats"][key] for key in COUNTERS},
    }


def summarize(runs):
    """실행 시간과 운영 지표를 집계한다."""
    seconds = [row["wall_seconds"] for row in runs]
    return {
        "runs": len(runs),
        "mean_seconds": statistics.mean(seconds),
        "median_seconds": statistics.median(seconds),
        "answered": sum(row["result"]["reason"] == "answered" for row in runs),
        "refused": sum(row["result"]["reason"] == "model_refused" for row in runs),
        "normal": sum(row["result"]["normal_termination"] for row in runs),
        "mean_counters": {key: statistics.mean(row["result"]["stats"][key] for row in runs) for key in COUNTERS},
    }


def benchmark(questions, repeat, warmup, runners, ensure_worker=lambda: None):
    """한 질문을 두 실행기로 순차 실행하고 반복별 순서를 교차한다."""
    runs = {name: [] for name in runners}
    records = []
    if warmup:
        for name, run in runners.items():
            ensure_worker()
            print(f"[Warmup] {name}", flush=True)
            run(questions[0])
    for iteration in range(repeat):
        for index, question in enumerate(questions):
            order = ("native", "langchain") if (iteration + index) % 2 == 0 else ("langchain", "native")
            pair = {}
            for name in order:
                ensure_worker()
                print(f"[Pair {len(records) + 1}] {name}: {question}", flush=True)
                start = time.perf_counter()
                raw = runners[name](question)
                elapsed = time.perf_counter() - start
                row = {"wall_seconds": elapsed, "result": normalize(raw)}
                pair[name] = row
                runs[name].append(row)
            records.append({
                "question": question, "iteration": iteration + 1, "order": list(order),
                **pair, "comparison": compare(pair["native"]["result"], pair["langchain"]["result"]),
            })
    summary = {name: summarize(rows) for name, rows in runs.items()}
    native = summary["native"]["mean_seconds"]
    langchain = summary["langchain"]["mean_seconds"]
    return {
        "pairs": len(records), "warmup": warmup,
        "matching_pairs": sum(row["comparison"]["response_match"] for row in records),
        "matching_counter_pairs": sum(all(row["comparison"]["counter_matches"].values()) for row in records),
        "summary": summary,
        "langchain_minus_native_seconds": langchain - native,
        "relative_difference_percent": (langchain / native - 1) * 100 if native > 0 else None,
        "records": records,
    }


def self_test():
    """GPU 및 LangChain 없이 결과 정규화와 비교 로직을 검증한다."""
    from copy import deepcopy
    from contextlib import redirect_stdout
    from io import StringIO

    verification = {"passed": True, "grounding": 0.9,
                    "applicability": {"YES": 0.95, "NO": 0.03, "UNCERTAIN": 0.02}}
    native = {"answer": "Example.", "reason": "answered", "normal_termination": True,
              "sources": [{"evidence_id": "e1", "chunk_id": "c1"}],
              "stats": {"controller_calls": 3, "tool_executions": 2}, "seconds": 1.0,
              "trace": [{"verification": verification}]}
    langchain = deepcopy(native)
    langchain["verification"] = langchain.pop("trace")[0]["verification"]
    assert compare(normalize(native), normalize(langchain))["response_match"]
    changed = deepcopy(langchain)
    changed["answer"] = "Different."
    assert not compare(normalize(native), normalize(changed))["response_match"]
    changed = deepcopy(langchain)
    changed["stats"]["repeated_calls"] = 1
    assert not compare(normalize(native), normalize(changed))["counter_matches"]["repeated_calls"]
    changed = deepcopy(langchain)
    changed.pop("verification")
    assert not compare(normalize(native), normalize(changed))["response_match"]
    with redirect_stdout(StringIO()):
        report = benchmark(["q1", "q2"], 2, True,
                           {"native": lambda q: native, "langchain": lambda q: langchain})
    assert report["pairs"] == report["matching_pairs"] == 4
    assert report["matching_counter_pairs"] == 4
    assert report["records"][0]["order"] != report["records"][2]["order"]
    assert report["summary"]["native"]["answered"] == 4
    print("LangChain Agent Benchmark Self Test: OK")


def main():
    """벤치마크 옵션을 처리하고 공유 모델 프로세스를 관리한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--question", action="append")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if any(not q.strip() or len(q) > 6000 for q in args.question):
        parser.error("Each question must contain 1 to 6000 characters")

    from .agent_model import ROOT, load_native_controller
    from .agent_pipeline import run_agent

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
            "langchain": lambda q: run_agent(q, worker, limits),
        }, ensure_worker)
    finally:
        if worker is not None:
            worker.close()

    report["worker_restarts"] = restarts
    report["model_startup_seconds_excluded"] = startup_seconds
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Report: {args.output}")
    print("\n[Native Agent vs LangChain Agent]")
    print(f"{'Backend':<12} {'Mean(s)':>9} {'Median(s)':>10} {'Answered':>10} {'Normal':>9} {'Calls':>7} {'Tools':>7} {'Repeat':>7}")
    for name, row in report["summary"].items():
        stats = row["mean_counters"]
        print(f"{name:<12} {row['mean_seconds']:>9.3f} {row['median_seconds']:>10.3f} "
              f"{row['answered']:>4}/{row['runs']:<5} {row['normal']:>3}/{row['runs']:<5} "
              f"{stats['controller_calls']:>7.2f} {stats['tool_executions']:>7.2f} {stats['repeated_calls']:>7.2f}")
    print(f"Matching Response Pairs: {report['matching_pairs']}/{report['pairs']}")
    print(f"Matching Counter Pairs: {report['matching_counter_pairs']}/{report['pairs']}")
    print(f"LangChain Time Difference: {report['langchain_minus_native_seconds']:+.3f}s")
    if report['relative_difference_percent'] is not None:
        print(f"LangChain Relative Difference: {report['relative_difference_percent']:+.2f}%")
    print(f"Worker Restarts: {restarts}")
    for row in report["records"]:
        fields = row["comparison"]["fields"]
        counters = row["comparison"]["counter_matches"]
        mismatches = [key for key, equal in {**fields, **counters}.items() if not equal]
        if mismatches:
            print(f"Mismatch (run {row['iteration']}): {row['question']}: {', '.join(mismatches)}")
    print("Response agreement is not an accuracy evaluation.")


if __name__ == "__main__":
    mp.freeze_support()
    main()
