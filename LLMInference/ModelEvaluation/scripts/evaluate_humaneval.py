"""HumanEval 고정 표본을 Ollama로 평가하고 Docker 안에서만 생성 코드를 채점한다."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import textwrap
import uuid

from ollama_client import DEFAULT_MODEL, chat

DATASET = "openai/openai_humaneval"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = "python:3.12-slim"
PROTOCOL = "zero-shot full-function or body completion; Docker check v1"

# 이 코드는 호스트가 아니라 격리된 Linux 컨테이너 내부에서만 실행한다.
# 표준 출력과 오류를 차단하고, 테스트 결과만 별도의 출력 채널로 반환한다.
# 이 방식은 일반적인 생성 코드 평가용이며 적대적 코드에 대한 완전한 보안 경계는 아니다.
RUNNER = '''
import json, os, signal, sys
payload = json.load(sys.stdin)
result_fd = os.dup(1)
null_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(null_fd, 1)
os.dup2(null_fd, 2)
os.close(null_fd)
class EvaluationTimeout(BaseException):
    pass
def timeout_handler(signum, frame):
    raise EvaluationTimeout()
signal.signal(signal.SIGALRM, timeout_handler)
signal.setitimer(signal.ITIMER_REAL, payload['timeout'])
try:
    namespace = {'__name__': '__candidate__'}
    exec(compile(payload['code'], '<candidate>', 'exec'), namespace)
    candidate = namespace[payload['entry_point']]
    tests = {'__name__': '__tests__'}
    exec(compile(payload['test'], '<tests>', 'exec'), tests)
    tests['check'](candidate)
    result = {'status': 'passed'}
except EvaluationTimeout:
    result = {'status': 'timeout'}
except BaseException as exc:
    result = {'status': 'failed', 'error_type': type(exc).__name__}
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
os.write(result_fd, (json.dumps(result) + '\\n').encode('utf-8'))
os.close(result_fd)
'''


def write_json(path, value):
    """재현 가능한 실험 기록을 UTF-8 JSON으로 저장한다."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_prompt(row):
    """함수 선언과 요구사항만 전달하고 정답 코드와 테스트는 제외한다."""
    return ("Complete the following Python function. Return only Python code, "
            "including the original imports and function signature. "
            "Do not include explanations or tests.\n\n" + row["prompt"])


def extract_code(raw, row):
    """단일 코드 블록이나 순수 코드를 추출하고 함수 본문만 있으면 원본 선언에 연결한다."""
    text = raw.strip("\r\n")
    if not text.strip():
        return None, "empty"
    # 코드 펜스가 하나로 응답 전체를 감싼 경우만 제거한다.
    fenced = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*", text,
                          re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip("\r\n")
    elif "```" in text:
        return None, "ambiguous_fence"
    entry = re.escape(row["entry_point"])
    if re.search(rf"(?m)^\s*def\s+{entry}\s*\(", text):
        # 완성된 함수는 원본 프롬프트와 중복 연결하지 않는다.
        return textwrap.dedent(text).strip("\r\n") + "\n", "full_function"
    if text.startswith((" ", "\t")):
        # 들여쓰기가 있는 함수 본문만 반환한 경우 원본 함수에 연결한다.
        return row["prompt"] + text + "\n", "body_completion"
    return text + "\n", "raw_code"


def image_info(image):
    """이미지의 실제 ID 및 저장소 digest를 확인하고 실행 중 같은 ID를 사용한다."""
    try:
        result = subprocess.run(["docker", "image", "inspect", image], capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Docker 확인 실패: {exc}") from exc
    if result.returncode:
        raise RuntimeError(f"Docker 엔진 또는 이미지 확인 실패: {result.stderr.strip()}\n"
                           f"Docker Desktop 실행 후 docker pull {image} 명령을 실행하세요.")
    item = json.loads(result.stdout)[0]
    if item.get("Os") != "linux":
        raise RuntimeError("Linux 컨테이너 이미지가 필요합니다.")
    return {"tag": image, "id": item["Id"], "repo_digests": item.get("RepoDigests") or []}


def docker_check(code, row, image_id, timeout=5):
    """문항별 새 컨테이너를 만들고 자원 및 접근을 제한한 상태에서 테스트한다."""
    name = "humaneval-" + uuid.uuid4().hex
    # 호스트 디렉터리 및 Docker 소켓을 마운트하지 않으며 네트워크와 권한을 제한한다.
    command = ["docker", "run", "--rm", "-i", "--name", name, "--pull=never",
               "--network=none", "--read-only", "--cap-drop=ALL",
               "--security-opt=no-new-privileges", "--user=65534:65534",
               "--memory=256m", "--memory-swap=256m", "--cpus=1", "--pids-limit=32",
               "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m", "--log-driver=none",
               "--entrypoint=python", image_id, "-I", "-B", "-c", RUNNER]
    payload = json.dumps({"code": code, "test": row["test"], "entry_point": row["entry_point"],
                          "timeout": timeout}, ensure_ascii=True).encode("utf-8")
    try:
        result = subprocess.run(command, input=payload, capture_output=True, timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        # 컨테이너 시작 지연과 실제 코드 시간 초과를 구분할 수 없는 경우 평가를 중단한다.
        return {"status": "runner_error", "error": "Docker 실행 외부 제한 시간 초과"}
    except OSError as exc:
        return {"status": "runner_error", "error": str(exc)}
    finally:
        # 정상 종료, 시간 초과, 사용자 중단 모두에서 남은 컨테이너를 정리한다.
        try:
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if result.returncode in (125, 126, 127):
        return {"status": "runner_error", "error": result.stderr.decode("utf-8", "replace")[-2000:]}
    if result.returncode != 0:
        return {"status": "failed", "error_type": f"container_exit_{result.returncode}"}
    try:
        value = json.loads(result.stdout.decode("utf-8"))
        if value.get("status") not in ("passed", "failed", "timeout"):
            raise ValueError("알 수 없는 채점 결과")
        return value
    except (UnicodeError, ValueError, AttributeError):
        # 정상적인 테스트 완료 신호가 없으면 통과로 인정하지 않는다.
        return {"status": "failed", "error_type": "missing_or_invalid_result"}


def self_test(row, image_id, timeout):
    """기준 정답, 잘못된 구현, 무한 루프의 채점 결과를 검산한다."""
    tests = [("기준 정답", row["prompt"] + row["canonical_solution"], "passed"),
             ("오답", row["prompt"] + "    return None\n", "failed"),
             ("무한 루프", row["prompt"] + "    while True:\n        pass\n", "timeout")]
    for name, code, expected in tests:
        result = docker_check(code, row, image_id, timeout)
        print(f"{name}: {result} | 기대={expected}")
        if result["status"] != expected:
            raise SystemExit("채점기 검산 실패: 실제 모델 평가를 실행하지 마세요.")
    print("채점기 검산 완료")


def select_rows(dataset, count, seed):
    """문항 ID로 정렬한 뒤 고정 난수로 표본을 추출한다."""
    rows = sorted(dataset, key=lambda row: int(row["task_id"].rsplit("/", 1)[1]))
    if count > len(rows):
        raise ValueError("표본 수가 전체 문항 수보다 많습니다.")
    return random.Random(seed).sample(rows, count)


def summarize(records, planned):
    """완료된 평가에서 문항당 한 번 생성한 코드의 통과율을 계산한다."""
    counts = Counter(record["status"] for record in records)
    passed = counts["passed"]
    complete = len(records) == planned and not (counts["api_error"] or counts["runner_error"])
    return {"total": len(records), "planned_total": planned, "passed": passed,
            "pass@1": passed / planned if complete else None,
            "failed": counts["failed"], "timeout": counts["timeout"],
            "unparsed": counts["unparsed"], "api_errors": counts["api_error"],
            "runner_errors": counts["runner_error"], "complete": complete}


def main():
    """고정 리비전과 표본으로 평가하거나 Docker 채점기를 검산한다."""
    parser = argparse.ArgumentParser(description="HumanEval 고정 표본 평가")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--limit", type=int, help="초기 검산용 최대 문항 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default="main", help="데이터셋 리비전 또는 커밋 SHA")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--timeout", type=int, default=5, help="컨테이너 내부 코드 실행 제한 시간(초)")
    parser.add_argument("--self-test", action="store_true", help="HumanEval/0의 채점기 검산만 실행")
    parser.add_argument("--inspect", action="store_true", help="데이터셋 구조와 표본만 출력")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results",
                        help="평가 결과의 상위 저장 경로")
    args = parser.parse_args()
    if args.samples < 1 or args.timeout < 1 or (args.limit is not None and args.limit < 1):
        parser.error("문항 수와 제한 시간은 1 이상이어야 합니다.")
    from datasets import load_dataset
    from huggingface_hub import HfApi
    # 이동 가능한 브랜치 이름을 실제 커밋 SHA로 해석한 뒤 그 SHA의 데이터를 로드한다.
    revision = args.revision if re.fullmatch(r"[0-9a-f]{40}", args.revision) else HfApi().dataset_info(DATASET, revision=args.revision).sha
    dataset = load_dataset(DATASET, split="test", revision=revision)
    rows = select_rows(dataset, args.samples, args.seed)
    if args.limit is not None:
        rows = rows[:args.limit]
    if args.inspect:
        print(json.dumps({"total": len(dataset), "columns": dataset.column_names,
                          "revision": revision, "sample_ids": [r["task_id"] for r in rows],
                          "prompt": build_prompt(rows[0])}, ensure_ascii=False, indent=2))
        return
    image = image_info(args.image)
    if args.self_test:
        row = next(row for row in dataset if row["task_id"] == "HumanEval/0")
        self_test(row, image["id"], args.timeout)
        return
    settings = {"temperature": 0.0, "seed": args.seed, "num_ctx": 4096, "num_predict": 512, "keep_alive": "10m"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    model_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", args.model)
    out = args.output_root.resolve() / "humaneval" / f"{stamp}_{model_name}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "sample.json", rows)
    write_json(out / "config.json", {"model": args.model, "dataset": DATASET, "revision": revision,
               "split": "test", "dataset_fingerprint": dataset._fingerprint,
               "sample_sha256": hashlib.sha256((out / "sample.json").read_bytes()).hexdigest(),
               "task_ids": [r["task_id"] for r in rows], "sampling_seed": args.seed,
               "settings": settings, "protocol": PROTOCOL, "image": image,
               "timeout_seconds": args.timeout, "generations_per_question": 1})
    records = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for i, row in enumerate(rows, 1):
            prompt = build_prompt(row)
            record = {"task_id": row["task_id"], "entry_point": row["entry_point"], "prompt": prompt}
            try:
                response = chat(prompt, model=args.model, **settings)
            except RuntimeError as exc:
                record.update(status="api_error", error=str(exc))
            else:
                raw = response["message"]["content"]
                code, mode = extract_code(raw, row)
                record.update(raw_response=raw, code=code, parse_mode=mode, api_response=response)
                if code is None:
                    record.update(status="unparsed")
                else:
                    record.update(docker_check(code, row, image["id"], args.timeout))
            record["passed"] = record["status"] == "passed"
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"[{i}/{len(rows)}] {row['task_id']} | {record['status']} | {record['passed']}", flush=True)
            if record["status"] in ("api_error", "runner_error"):
                break
    summary = summarize(records, len(rows))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"결과 저장 위치: {out}")
    if not summary["complete"]:
        raise SystemExit("평가 미완료: API 또는 Docker 오류를 확인하세요.")


# 다른 평가 모듈에서 가져올 때 자동 실행하지 않는다.
if __name__ == "__main__":
    main()
