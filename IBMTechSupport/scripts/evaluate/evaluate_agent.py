"""Compare static C1 with the agent, or replay the first attempt from C1 logs."""

import argparse
import json
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from math import ceil
from pathlib import Path

from agent.harness import ABSTAIN, Attempt, Verification
from agent.runtime import CONFIG, ROOT, build_agent
from evaluate import context_preservation_experiment as cp
from evaluate import evaluate_stage2_quality as quality
from evaluate.common import check_output, load_records, percentage, save_json, token_f1

DEFAULT_DATASET = ROOT / "data/processed/val_106.json"
C1_LOG = ROOT / "evaluate_results/120/context_preservation"


def summarize(rows):
    answerable = [row for row in rows if not row["is_impossible"]]
    impossible = [row for row in rows if row["is_impossible"]]
    correct = sum(row["grade"]["verdict"] == "CORRECT" for row in answerable)
    false_refusal = sum(row["answer"] == ABSTAIN for row in answerable)
    impossible_response = sum(row["answer"] != ABSTAIN for row in impossible)
    n, m = len(answerable), len(impossible)
    return {
        "answerable": n,
        "unanswerable": m,
        "technical_correct": correct,
        "technical_correctness_pct": percentage(correct, n),
        "false_refusal": false_refusal,
        "false_refusal_pct": percentage(false_refusal, n),
        "impossible_response": impossible_response,
        "impossible_response_pct": percentage(impossible_response, m),
        "token_f1_pct": percentage(sum(token_f1(r["answer"], r["reference"]) for r in answerable), n),
        "grade_counts": dict(Counter(row["grade"]["verdict"] for row in rows)),
    }


def normalize_judge_format(grade):
    # Normalize only an isolated known label; do not repair semantic misjudgments.
    raw = grade.get("raw")
    if grade.get("format_valid") is not False or not isinstance(raw, str):
        return grade
    lines = raw.strip().splitlines()
    if not lines:
        return grade
    match = re.fullmatch(r"(?:\*\*)?(CORRECT|INCORRECT|UNCERTAIN)(?:\*\*)?", lines[0].strip(), re.I)
    if not match:
        return grade
    return {**grade, "original_verdict": grade["verdict"],
            "verdict": match.group(1).upper(), "format_normalized": True,
            "reason": "\n".join(lines[1:]).strip()}


def graded_row(record, answer, judge, **extra):
    if record["is_impossible"]:
        grade = quality.fixed("NOT_APPLICABLE", "No reference answer")
    elif answer == ABSTAIN:
        grade = quality.fixed("REFUSED", "Exact refusal marker")
    else:
        grade = judge(record, answer)
    return {
        "id": record["id"],
        "is_impossible": record["is_impossible"],
        "reference": record["answer"],
        "answer": answer,
        "grade": grade,
        **extra,
    }


def nearest_rank(values, percentile):
    return round(sorted(values)[ceil(len(values) * percentile) - 1], 4)


def runtime_summary(rows):
    retried = [r for r in rows if len(r["trace"]["attempts"]) == 2]
    latency = [r["trace"]["seconds"] for r in rows]
    return {
        **summarize(rows),
        "retries": len(retried),
        "retry_strategies": dict(Counter(r["trace"]["attempts"][1]["strategy"] for r in retried)),
        "identical_context_skips": sum(r["trace"]["retry_skipped"] == "identical_context" for r in rows),
        "retry_answers_accepted": sum(r["answer"] != ABSTAIN for r in retried),
        "retry_technical_correct": sum(r["grade"]["verdict"] == "CORRECT" for r in retried),
        "p50_seconds": nearest_rank(latency, 0.50),
        "p95_seconds": nearest_rank(latency, 0.95),
    }


def run_live(dataset, limit):
    import yaml

    records = load_records(str(dataset), limit)
    with CONFIG.open(encoding="utf-8") as file:
        model_dir = ROOT / yaml.safe_load(file)["model"]["path"]

    # No labels, references or IDs enter the runtime tools.
    with redirect_stdout(sys.stderr):
        agent = build_agent()
        predictions = [agent.compare(record["question"]) for record in records]
        del agent
        evaluator = quality.Evaluator(model_dir)

    grades = {}

    def judge(record, answer):
        key = (record["id"], answer)
        if key not in grades:
            grades[key] = evaluator.evaluate(
                quality.CORRECT_SYSTEM,
                {
                    "question": record["question"],
                    "candidate_answer": answer,
                    "reference_answer": record["answer"],
                    "reference_documents": quality.gold_excerpts(record),
                },
                quality.CORRECT_LABELS,
            )
        return normalize_judge_format(grades[key])

    arms = {"c1": [], "agent": []}
    for record, pair in zip(records, predictions, strict=True):
        for arm, result in zip(arms, pair, strict=True):
            arms[arm].append(graded_row(
                record, result.answer, judge, question=record["question"], trace=result.as_dict(),
            ))

    return {
        "mode": "live_paired",
        "dataset": str(dataset),
        "dataset_sha256": quality.sha256(dataset),
        "technical_judge": "Qwen2.5-1.5B-Instruct automatic judge",
        "arms": {arm: runtime_summary(rows) for arm, rows in arms.items()},
        "rows": arms,
    }


def replay_first_attempt():
    records = load_records(str(cp.TEST))
    manifest = cp.read(C1_LOG / "manifest.json")
    if manifest["source_files"]["data/processed/test_clean.json"] != cp.sha(cp.TEST):
        raise ValueError("C1 dataset hash changed.")
    candidates = cp.read(C1_LOG / "c1/candidates.json")
    selected = cp.read(C1_LOG / "c1/selected.json")
    ranked = cp.read(cp.SRC / "retrieval.json")
    grades = cp.read(C1_LOG / "technical_cache.json")
    arms = {"c1": [], "agent_first_attempt_only": []}
    decisions = Counter()

    def judge(record, answer):
        return grades[cp.key(record["id"], answer)]

    for record, candidate, previous, docs in zip(records, candidates, selected, ranked, strict=True):
        if {row["id"] for row in (record, candidate, previous, docs)} != {record["id"]}:
            raise ValueError("C1 replay input IDs differ.")
        selection = cp.full_chunks(docs["documents"][:3], limit=3)
        if selection != previous["documents"]:
            raise ValueError(f"C1 context mismatch for {record['id']}")
        verification = None
        if candidate["app"] is not None and candidate["nli"] is not None:
            scores = candidate["app"]["probabilities"]
            verification = Verification(
                candidate["nli"]["grounding"], scores["YES"], scores["NO"], scores["UNCERTAIN"],
            )
        attempt = Attempt("stage3", record["question"], selection, candidate["candidate_answer"], verification)
        for i, (arm, rows) in enumerate(arms.items()):
            decision = attempt.decision(agent=bool(i))
            if i:
                decisions[decision] += 1
            answer = attempt.candidate if decision == "accepted" else ABSTAIN
            rows.append(graded_row(record, answer, judge))

    summary = {arm: summarize(rows) for arm, rows in arms.items()}
    return {
        "mode": "cached_first_attempt_only",
        "dataset": cp.TEST.name,
        "dataset_previously_used": True,
        "retried": False,
        "technical_judge": "cached Qwen2.5-1.5B-Instruct automatic grades",
        "would_trigger_retry": len(records) - decisions["accepted"],
        "agent_first_attempt_decisions": dict(decisions),
        "arms": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay-c1", action="store_true", help="Replay the historical first attempt without models.")
    args = parser.parse_args()
    try:
        check_output(args.output)
        if args.replay_c1 and (args.dataset != DEFAULT_DATASET or args.limit):
            parser.error("--replay-c1 uses the full historical C1 dataset")
        result = replay_first_attempt() if args.replay_c1 else run_live(args.dataset, args.limit)
        if args.output:
            save_json(args.output, result)
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
