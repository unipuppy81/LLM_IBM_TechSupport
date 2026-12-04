"""기준 실험의 조건을 유지하며 두 벤치마크를 순차 실행하고 메타데이터를 보존한다."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from urllib.request import urlopen

import compare_results as verification
import evaluate_humaneval as human
from ollama_client import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
BASE_URL = "http://localhost:11434"
KINDS = ("mmlu_pro", "humaneval")


def now():
    """UTC 시각을 기록한다."""
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    """중간 상태까지 안전하게 보존하도록 JSON을 원자적으로 교체한다."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def command(args):
    """보조 명령의 출력과 실패 여부를 함께 기록한다."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=30, cwd=ROOT)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "error": str(exc)}


def api(endpoint):
    """기존 추론 클라이언트와 동일한 로컬 서버에서 메타데이터를 조회한다."""
    with urlopen(BASE_URL + endpoint, timeout=15) as response:
        return json.load(response)


def snapshot(model):
    """모델 식별자와 현재 적재 상태를 기록하며 조회 실패도 숨기지 않는다."""
    result = {"timestamp_utc": now(), "model": None, "running": [], "errors": []}
    for endpoint in ("/api/tags", "/api/ps", "/api/version"):
        try:
            value = api(endpoint)
            if endpoint == "/api/tags":
                result["model"] = next((m for m in value["models"]
                                         if model in (m.get("name"), m.get("model"))), None)
            elif endpoint == "/api/ps":
                result["running"] = value["models"]
            else:
                result["ollama_version"] = value.get("version")
        except Exception as exc:
            result["errors"].append(f"{endpoint}: {exc}")
    result["ollama_ps"] = command(["ollama", "ps"])
    result["nvidia_smi"] = command(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,driver_version", "--format=csv"])
    return result


def digest(snap):
    """태그가 가리키는 전체 모델 digest를 반환한다."""
    value = (snap.get("model") or {}).get("digest")
    return value if isinstance(value, str) and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value) else None


def baseline(kind):
    """기존 FP16 기준 실행의 설정과 표본을 검증해 읽는다."""
    path = ROOT / "results" / kind / verification.DEFAULT_RUNS[kind][0]
    checked = verification.inspect_run(path)
    if checked["issues"]:
        raise RuntimeError(f"기준 실행 검산 실패: {checked['issues']}")
    return path, checked["config"]


def build_command(kind, model, config, limit, output_root=None):
    """기존 실행의 리비전, 표본 수, 시드와 Docker 조건을 재사용한다."""
    args = [sys.executable, "-u", str(SCRIPTS / f"evaluate_{kind}.py"),
            "--model", model, "--revision", config["revision"],
            "--seed", str(config["settings"]["seed"])]
    if kind == "mmlu_pro":
        args += ["--per-category", str(config["per_category"])]
    else:
        args += ["--samples", str(len(config["task_ids"])), "--image", config["image"]["id"],
                 "--timeout", str(config["timeout_seconds"])]
    if output_root is not None:
        args += ["--output-root", str(output_root)]
    if limit is not None:
        args += ["--limit", str(limit)]
    return args


def run_child(args, log_path):
    """하위 프로세스의 출력을 실시간 표시하고 로그 및 결과 경로를 수집한다."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    result_path = None
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", env=env, cwd=ROOT) as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    if line.startswith("결과 저장 위치: "):
                        result_path = Path(line.strip().split(": ", 1)[1]).resolve()
                return proc.wait(), result_path
            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise


def check_against_baseline(kind, path, base_path, base, limit):
    """전체 실행은 기존 비교기를 사용하고 검산 실행은 기준 표본의 앞부분과 대조한다."""
    run = verification.inspect_run(path)
    if run["issues"]:
        raise RuntimeError(f"실행 검산 실패: {run['issues']}")
    if limit is None:
        pair = verification.compare_pair(verification.inspect_run(base_path), run)
        if not pair["comparable"]:
            raise RuntimeError(f"기준 조건 불일치: {pair['checks']}")
        return run["summary"], pair["checks"]
    config = run["config"]
    fields = ["dataset", "revision", "split", "settings", "protocol"]
    fields += ["per_category"] if kind == "mmlu_pro" else ["sampling_seed", "timeout_seconds", "generations_per_question"]
    checks = {key: key in config and config[key] == base.get(key) for key in fields}
    rows = verification.read_json(path / "sample.json")
    expected = verification.read_json(base_path / "sample.json")[:limit]
    checks["sample_prefix"] = rows == expected
    if kind == "humaneval":
        checks["docker_image_id"] = config["image"]["id"] == base["image"]["id"]
        checks["docker_repo_digests"] = bool(base["image"]["repo_digests"]) and set(config["image"]["repo_digests"]) == set(base["image"]["repo_digests"])
    if not all(checks.values()):
        raise RuntimeError(f"기준 조건 불일치: {checks}")
    return run["summary"], checks


def report(path, data):
    """실행 상태와 점수를 읽기 쉬운 Markdown 표로 저장한다."""
    lines = ["# Integrated Evaluation", "", f"- Model: `{data['model']}`", f"- Status: **{data['status']}**", "",
             "| Benchmark | Score | Samples | Status | Wall time (s) |", "|---|---:|---:|---|---:|"]
    if data.get("machine"):
        lines.insert(3, f"- Machine: `{data['machine']}`")
    for step in data["runs"]:
        summary = step.get("summary", {})
        score = summary.get("accuracy", summary.get("pass@1"))
        lines.append(f"| {step['benchmark']} | {format(score, '.2%') if score is not None else '—'} | {summary.get('total', '—')} | {step['status']} | {step.get('wall_seconds', '—')} |")
    lines += ["", "- 원본 결과 경로와 실행 전후 모델 메타데이터는 manifest.json 참조.",
              "- 벽시계 시간에는 데이터 로딩 및 Docker 채점 등이 포함되며 순수 추론 시간이 아니다.",
              "- GPU 정보는 실행 전후 스냅샷이며 최대 사용량이나 연속 측정값이 아니다.",
              "- Digest 일치는 실행 전후 태그 조회 결과이며 모든 개별 요청의 불변성을 보장하지 않는다."]
    if data.get("error"):
        lines.extend(["", "## 오류", "", str(data["error"])])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    """기준 조건을 확인한 후 평가를 순차 실행하고 실패 시 후속 실행을 중단한다."""
    parser = argparse.ArgumentParser(description="MMLU-Pro 및 HumanEval 통합 평가")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="설치된 정확한 모델 태그")
    parser.add_argument("--benchmark", choices=["both", *KINDS], default="both")
    parser.add_argument("--limit", type=int, help="벤치마크별 검산 문항 수")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results",
                        help="통합 및 개별 평가 결과의 상위 저장 경로")
    parser.add_argument("--machine", choices=["COM1", "COM2"], help="실제 실험 장비 식별자")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    if args.limit is not None and args.limit < 1:
        parser.error("문항 수는 1 이상이어야 합니다.")
    if ":" not in args.model:
        parser.error("모델 태그를 명시하세요. 예: qwen2.5:7b-instruct-q4_K_M")
    kinds = KINDS if args.benchmark == "both" else (args.benchmark,)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = output_root / "integrated" / (stamp + "_" + re.sub(r"[^a-zA-Z0-9_.-]", "_", args.model))
    out.mkdir(parents=True, exist_ok=False)
    data = {"model": args.model, "status": "running", "started_at_utc": now(), "limit": args.limit,
            "benchmarks": list(kinds), "runs": [], "python": sys.version, "platform": platform.platform(),
            "git_head": command(["git", "rev-parse", "HEAD"]),
            "git_status": command(["git", "status", "--porcelain"]),
            "script_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                              (SCRIPTS / name for name in ("evaluate.py", "evaluate_mmlu_pro.py", "evaluate_humaneval.py", "compare_results.py", "ollama_client.py"))}}
    if args.machine is not None:
        data["machine"] = args.machine
    data["output_root"] = str(output_root)
    def persist():
        """현재 상태를 디스크에 보존한다."""
        save(out / "manifest.json", data)
    persist()
    try:
        bases = {kind: baseline(kind) for kind in kinds}
        data["baseline_paths"] = {k: str(v[0]) for k, v in bases.items()}
        data["initial_snapshot"] = snapshot(args.model)
        expected_digest = digest(data["initial_snapshot"])
        if not expected_digest:
            raise RuntimeError("설치된 모델의 전체 digest 확인 실패: Ollama 서버 및 모델 태그를 확인하세요.")
        if "humaneval" in kinds:
            image = bases["humaneval"][1]["image"]
            actual = human.image_info(image["id"])
            data["docker_image"] = actual
            if actual["id"] != image["id"] or not image["repo_digests"] or set(actual["repo_digests"]) != set(image["repo_digests"]):
                raise RuntimeError("기준 Docker 이미지와 일치하지 않습니다.")
        persist()
        for kind in kinds:
            base_path, config = bases[kind]
            step = {"benchmark": kind, "status": "running", "before": snapshot(args.model),
                    "command": build_command(kind, args.model, config, args.limit, output_root)}
            data["runs"].append(step)
            persist()
            if digest(step["before"]) != expected_digest:
                raise RuntimeError("실행 전 모델 digest 불일치 또는 조회 실패")
            start = time.monotonic()
            try:
                code, path = run_child(step["command"], out / f"{kind}.log")
                step.update(returncode=code, result_path=str(path) if path else None)
            finally:
                step["wall_seconds"] = round(time.monotonic() - start, 3)
                step["after"] = snapshot(args.model)
                persist()
            if code != 0 or path is None:
                raise RuntimeError(f"{kind} 실행 실패: exit={code}, 로그 확인 필요")
            if path.parent != (output_root / kind).resolve():
                raise RuntimeError("하위 평가 결과 경로가 예상 디렉터리와 다릅니다.")
            run_config = verification.read_json(path / "config.json")
            if run_config.get("model") != args.model:
                raise RuntimeError("결과 모델 태그 불일치")
            if digest(step["after"]) != expected_digest:
                raise RuntimeError("실행 후 모델 digest 불일치 또는 조회 실패")
            loaded = [m for m in step["after"]["running"]
                      if args.model in (m.get("name"), m.get("model"))]
            step["warnings"] = list(step["after"]["errors"])
            if not loaded:
                step["warnings"].append("실행 후 대상 모델 적재 상태 미확인")
            elif any(m.get("digest") != expected_digest for m in loaded):
                raise RuntimeError("적재된 모델 digest와 설치 모델 digest 불일치")
            step["summary"], step["baseline_checks"] = check_against_baseline(kind, path, base_path, config, args.limit)
            # 신규 실행만 보강하며 과거 결과와 채점 파일은 수정하지 않는다.
            run_config["model_digest"] = expected_digest
            run_config["model_digest_source"] = "Ollama /api/tags before and after benchmark"
            run_config["integrated_run"] = out.name
            if args.machine is not None:
                run_config["machine"] = args.machine
            save(path / "config.json", run_config)
            step["status"] = "passed"
            persist()
        data["status"] = "passed"
    except (Exception, KeyboardInterrupt) as exc:
        data["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        data["error"] = str(exc) or type(exc).__name__
        for step in data["runs"]:
            if step["status"] == "running":
                step["status"] = data["status"]
    finally:
        data["finished_at_utc"] = now()
        persist()
        report(out / "INTEGRATED_RESULTS.md", data)
        print(f"통합 평가: {data['status'].upper()}\n결과 저장 위치: {out}", flush=True)
        if data.get("error"):
            print(f"오류: {data['error']}", file=sys.stderr)
    return 0 if data["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
