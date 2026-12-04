"""저장된 평가 결과의 무결성과 비교 조건을 검증하고 실패 사례를 정리한다."""

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import evaluate_mmlu_pro as mmlu
import evaluate_humaneval as human

ROOT = Path(__file__).resolve().parents[1]
# 현재 실험의 실행 ID를 명시해 검산용 3문항 결과나 다른 실험이 섞이지 않게 한다.
DEFAULT_RUNS = {
    "mmlu_pro": [
        "20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16",
        "20261203T144221_830102Z_qwen2.5_1.5b-instruct-q4_K_M",
        "20261203T144828_765004Z_qwen2.5_7b-instruct-q4_K_M",
        "20261203T145249_966143Z_qwen2.5_14b-instruct-q4_K_M",
    ],
    "humaneval": [
        "20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16",
        "20261203T144545_599623Z_qwen2.5_1.5b-instruct-q4_K_M",
        "20261203T145118_568843Z_qwen2.5_7b-instruct-q4_K_M",
        "20261203T145625_159031Z_qwen2.5_14b-instruct-q4_K_M",
    ],
}


def read_json(path):
    """UTF-8 JSON 파일을 읽는다."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, obj):
    """검증 결과를 UTF-8 JSON 파일로 저장한다."""
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require(condition, message, issues):
    """조건을 만족하지 못한 경우 원인을 기록한다."""
    if not condition:
        issues.append(message)


def inspect_run(path):
    """실행 하나의 표본, 프롬프트, 기록 및 요약 점수를 검산한다."""
    config = read_json(path / "config.json")
    rows = read_json(path / "sample.json")
    records = [json.loads(line) for line in (path / "predictions.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    summary = read_json(path / "summary.json")
    if config["dataset"] == mmlu.DATASET:
        kind, module, key, ids_key, flag = "mmlu_pro", mmlu, "question_id", "question_ids", "correct"
    elif config["dataset"] == human.DATASET:
        kind, module, key, ids_key, flag = "humaneval", human, "task_id", "task_ids", "passed"
    else:
        raise ValueError(f"지원하지 않는 데이터셋: {config['dataset']}")
    issues, warnings, cases = [], [], []
    ids = [row[key] for row in rows]
    record_ids = [row[key] for row in records]
    actual_hash = hashlib.sha256((path / "sample.json").read_bytes()).hexdigest()
    require(actual_hash == config.get("sample_sha256"), "sample.json SHA-256 불일치", issues)
    require(bool(ids) and len(ids) == len(set(ids)), "표본이 비어 있거나 문항 ID가 중복됨", issues)
    require(ids == config.get(ids_key), "config.json 문항 ID 또는 순서 불일치", issues)
    require(ids == record_ids, "predictions.jsonl 문항 ID 또는 순서 불일치", issues)
    require(summary.get("complete") is True, "평가가 완료되지 않음", issues)
    require(isinstance(config.get("settings"), dict), "생성 설정 누락", issues)
    require(bool(config.get("protocol")), "채점 프로토콜 누락", issues)
    require(bool(config.get("revision")), "데이터셋 리비전 누락", issues)
    if kind == "humaneval":
        require(bool(config.get("image", {}).get("id")), "Docker 이미지 ID 누락", issues)
        require(config.get("generations_per_question") == 1, "문항당 한 번 생성한 실험이 아님", issues)
        require(isinstance(config.get("timeout_seconds"), int) and config["timeout_seconds"] > 0, "실행 제한 시간 누락 또는 오류", issues)
    if not config.get("model_digest"):
        warnings.append("실행 시점 모델 digest가 config.json에 없어 검증할 수 없음")
    row_map = {row[key]: row for row in rows}
    for record in records:
        ident = record[key]
        row = row_map.get(ident)
        if row is None:
            continue
        require(record.get("prompt") == module.build_prompt(row), f"{ident}: 현재 프롬프트 빌더와 저장된 프롬프트 불일치", issues)
        status = record.get("status")
        valid = {"ok", "unparsed", "api_error"} if kind == "mmlu_pro" else {"passed", "failed", "timeout", "unparsed", "api_error", "runner_error"}
        require(status in valid, f"{ident}: 알 수 없는 상태 {status}", issues)
        api = record.get("api_response")
        if status != "api_error":
            require(isinstance(api, dict), f"{ident}: API 원본 응답 누락", issues)
        if isinstance(api, dict):
            require(api.get("model") == config.get("model"), f"{ident}: 응답 모델 태그 불일치", issues)
            require(api.get("done") is True, f"{ident}: API 응답 미완료", issues)
            require(api.get("message", {}).get("content") == record.get("raw_response"), f"{ident}: 원본 응답 불일치", issues)
            if kind == "mmlu_pro":
                # 기존 파서를 그대로 사용하므로 원본 실험의 채점 정책을 바꾸지 않는다.
                scored = module.score_row(row, api)
                for field in ("prediction", "answer", "category", "letter_only", "status", "correct"):
                    require(record.get(field) == scored[field], f"{ident}: {field} 재채점 불일치", issues)
            else:
                code, mode = human.extract_code(record["raw_response"], row)
                require(record.get("code") == code and record.get("parse_mode") == mode, f"{ident}: 코드 추출 결과 불일치", issues)
                require((code is None) == (status == "unparsed"), f"{ident}: 코드 추출 상태 불일치", issues)
        if kind == "mmlu_pro":
            require(record.get(flag) is (record.get("prediction") == row["answer"]), f"{ident}: 정오 판정 불일치", issues)
        else:
            # 생성 코드를 실행하지 않고 저장된 통과 여부만 검산한다.
            require(record.get(flag) is (status == "passed"), f"{ident}: 통과 상태 불일치", issues)
        if status in ({"unparsed", "api_error"} if kind == "mmlu_pro" else {"failed", "timeout", "unparsed", "api_error", "runner_error"}):
            case = {"benchmark": kind, "model": config["model"], "run": path.name,
                    "id": ident, "status": status, "raw_response": record.get("raw_response"),
                    "done_reason": (api or {}).get("done_reason"), "eval_count": (api or {}).get("eval_count"),
                    "prompt": record.get("prompt")}
            if kind == "mmlu_pro":
                case.update(answer=row["answer"], options=row["options"], prediction=record.get("prediction"))
            else:
                case.update(code=record.get("code"), error_type=record.get("error_type"),
                            error=record.get("error"), timeout_seconds=config.get("timeout_seconds"))
            cases.append(case)
    if kind == "mmlu_pro":
        recomputed = mmlu.summarize(records)
        recomputed.update(complete=len(records) == len(rows) and recomputed["api_errors"] == 0, planned_total=len(rows))
        if not recomputed["complete"]:
            recomputed["accuracy"] = None
    else:
        recomputed = human.summarize(records, len(rows))
    require(summary == recomputed, "summary.json과 문항별 결과 재집계 불일치", issues)
    return {"benchmark": kind, "run": path.name, "path": str(path), "model": config["model"],
            "config": config, "actual_sample_sha256": actual_hash, "summary": recomputed,
            "issues": issues, "warnings": warnings, "cases": cases,
            "prompts": [r.get("prompt") for r in records], "ids": ids,
            "outcomes": {r[key]: r[flag] for r in records}}


def compare_pair(a, b):
    """동일 벤치마크 내 두 실행의 조건과 문항별 정오 변화를 비교한다."""
    fields = ["dataset", "revision", "split", "settings", "protocol", "sample_sha256"]
    if a["benchmark"] == "mmlu_pro":
        fields += ["per_category", "limit", "question_ids"]
    else:
        fields += ["task_ids", "sampling_seed", "timeout_seconds", "generations_per_question"]
    checks = {field: field in a["config"] and field in b["config"] and a["config"][field] == b["config"][field] for field in fields}
    checks["sample_file_hash"] = a["actual_sample_sha256"] == b["actual_sample_sha256"]
    checks["saved_prompts"] = a["prompts"] == b["prompts"]
    if a["benchmark"] == "humaneval":
        ai, bi = a["config"].get("image", {}), b["config"].get("image", {})
        checks["docker_image_id"] = bool(ai.get("id")) and ai.get("id") == bi.get("id")
        checks["docker_repo_digests"] = set(ai.get("repo_digests", [])) == set(bi.get("repo_digests", [])) and bool(ai.get("repo_digests"))
    # 데이터셋 fingerprint는 라이브러리 환경에도 영향을 받을 수 있으므로 별도 참고로 기록한다.
    fingerprint_equal = bool(a["config"].get("dataset_fingerprint")) and a["config"].get("dataset_fingerprint") == b["config"].get("dataset_fingerprint")
    comparable = all(checks.values()) and not a["issues"] and not b["issues"]
    transitions = None
    if comparable:
        transitions = {"both_correct": [], "only_first_correct": [], "only_second_correct": [], "both_incorrect": []}
        for ident in a["ids"]:
            x, y = a["outcomes"][ident], b["outcomes"][ident]
            name = "both_correct" if x and y else "only_first_correct" if x else "only_second_correct" if y else "both_incorrect"
            transitions[name].append(ident)
    return {"benchmark": a["benchmark"], "first": a["model"], "second": b["model"],
            "first_run": a["run"], "second_run": b["run"], "checks": checks,
            "dataset_fingerprint_equal": fingerprint_equal, "comparable": comparable, "transitions": transitions}


def markdown(report):
    """검증 결과를 GitHub에서 읽을 수 있는 Markdown 표로 변환한다."""
    lines = ["# Model Evaluation — Verification", "", f"검증 결과: **{report['status']}**", "",
             "저장된 기록의 오프라인 검산이다. 모델 재추론 및 HumanEval 코드 재실행은 수행하지 않았다.", "",
             "## 1. 실행별 검산", "", "| Benchmark | Model | Score | 검증 오류 | 참고 사항 |", "|---|---|---:|---:|---|"]
    for run in report["runs"]:
        s = run["summary"]
        score = s.get("accuracy", s.get("pass@1"))
        value = "미완료" if score is None else f"{score:.2%}"
        lines.append(f"| {run['benchmark']} | `{run['model']}` | {value} | {len(run['issues'])} | {'; '.join(run['warnings']) or '—'} |")
    for run in report["runs"]:
        if run["issues"]:
            lines.extend(["", f"### {run['run']}", *[f"- {issue}" for issue in run["issues"]]])
    lines += ["", "## 2. 실행 간 비교 조건", "", "| Benchmark | First | Second | 비교 가능 | 불일치 항목 |", "|---|---|---|---|---|"]
    for pair in report["pairs"]:
        bad = ", ".join(k for k, v in pair["checks"].items() if not v) or "—"
        lines.append(f"| {pair['benchmark']} | `{pair['first']}` | `{pair['second']}` | {'예' if pair['comparable'] else '아니오'} | {bad} |")
    lines += ["", "## 3. 문항별 정오 변화", "", "| Benchmark | First | Second | 둘 다 정답 | First만 정답 | Second만 정답 | 둘 다 오답 처리 |", "|---|---|---|---:|---:|---:|---:|"]
    for p in report["pairs"]:
        if p["transitions"] is not None:
            counts = " | ".join(str(len(v)) for v in p["transitions"].values())
            lines.append(f"| {p['benchmark']} | `{p['first']}` | `{p['second']}` | {counts} |")
    lines += ["", "## 4. 추출 실패 및 시간 초과", "", "| Benchmark | Model | ID | 상태 | 생성 종료 이유 | 생성 토큰 |", "|---|---|---|---|---|---:|"]
    for c in report["cases"]:
        if c["status"] != "failed":
            lines.append(f"| {c['benchmark']} | `{c['model']}` | {c['id']} | {c['status']} | {c['done_reason']} | {c['eval_count']} |")
    lines += ["", "원본 응답, 선택지, 생성 코드 및 오류 유형은 `failure_cases.json` 참조. 추출 실패 또는 timeout의 원인은 자동으로 단정하지 않는다.", "",
              "## 5. 검증 범위와 한계", "", "- 저장 파일의 내부 일관성과 현재 채점/파싱 구현을 검산한다.", "- HumanEval의 테스트 통과 여부는 저장된 상태를 재집계한 값이며 실제 코드의 기능을 다시 검증한 것은 아니다.", "- 모델 digest 및 평가 시점 GPU 적재 상태 등 기록되지 않은 값은 확인할 수 없다.", "- 동일 표본과 설정은 점수 비교의 필요조건이며 모델 크기나 양자화의 인과 효과를 보장하지 않는다.", ""]
    return "\n".join(lines)


def main():
    """지정된 평가 결과를 비교하고 새 검증 디렉터리에 보고서를 저장한다."""
    parser = argparse.ArgumentParser(description="평가 결과 오프라인 검산 및 비교")
    parser.add_argument("--run-dir", type=Path, action="append", help="비교할 실행 경로(반복 지정); 생략 시 현재 8개 실행")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "comparison")
    args = parser.parse_args()
    paths = args.run_dir or [ROOT / "results" / kind / name for kind, names in DEFAULT_RUNS.items() for name in names]
    if len(paths) != len(set(p.resolve() for p in paths)):
        parser.error("같은 실행 디렉터리를 중복 지정할 수 없습니다.")
    runs = []
    for path in paths:
        try:
            runs.append(inspect_run(path))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise SystemExit(f"실행 기록 읽기 또는 검산 실패: {path}\n{exc}") from exc
    pairs = [compare_pair(a, b) for a, b in itertools.combinations(runs, 2) if a["benchmark"] == b["benchmark"]]
    if not pairs:
        parser.error("같은 벤치마크의 실행을 최소 2개 지정하세요.")
    cases = [case for run in runs for case in run["cases"]]
    success = all(not r["issues"] for r in runs) and all(p["comparable"] for p in pairs)
    report = {"status": "PASS" if success else "FAIL", "runs": [{k: v for k, v in r.items() if k not in {"cases", "prompts", "ids", "outcomes"}} for r in runs], "pairs": pairs, "cases": cases}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output_root / stamp
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "comparison.json", {k: v for k, v in report.items() if k != "cases"})
    write_json(out / "failure_cases.json", cases)
    (out / "VERIFICATION.md").write_text(markdown(report), encoding="utf-8")
    for run in runs:
        print(f"{run['benchmark']} | {run['model']} | {'PASS' if not run['issues'] else 'FAIL'} | {len(run['issues'])}개 오류")
    print(f"비교 조건: {sum(p['comparable'] for p in pairs)}/{len(pairs)} 쌍 일치")
    print(f"추출 실패: {sum(c['status'] == 'unparsed' for c in cases)}건 / 시간 초과: {sum(c['status'] == 'timeout' for c in cases)}건")
    print(f"검증 결과: {report['status']}\n결과 저장 위치: {out}")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
