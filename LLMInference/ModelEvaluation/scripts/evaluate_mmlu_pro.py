"""MMLU-Pro의 고정 표본을 Ollama로 평가하고 문항별 결과와 정확도를 저장한다."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from string import ascii_uppercase

from ollama_client import DEFAULT_MODEL, chat

DATASET = "TIGER-Lab/MMLU-Pro"
# 공개 평가 구현에서 사용하는 데이터셋 리비전으로 고정한다.
REVISION = "3373e0b32277875b8db2aa555a333b78a08477ea"
ROOT = Path(__file__).resolve().parents[1]


def build_prompt(row):
    """정답을 제외한 질문과 선택지만 프롬프트에 포함한다."""
    choices = "\n".join(f"{letter}. {option}" for letter, option in zip(ascii_uppercase, row["options"]))
    return ("Answer the following multiple-choice question. "
            "Respond with only the letter of the correct option.\n\n"
            f"{row['question']}\n\n{choices}\n\nAnswer:")


def extract_answer(text, option_count, options=None):
    """단일 선택지 또는 해당 선택지의 내용과 정확히 일치하는 응답을 추출한다."""
    allowed = ascii_uppercase[:option_count]
    match = re.fullmatch(r"(?:Answer\s*:\s*)?\(?([A-Z])\)?[.)]?", text.strip(), re.IGNORECASE)
    if match and match.group(1).upper() in allowed:
        return match.group(1).upper()
    # 선택지 문자와 내용이 함께 출력된 경우 실제 선택지 내용과 일치하는지 확인한다.
    # 임의의 설명, 복수 답변, 문자와 내용이 불일치하는 응답은 허용하지 않는다.
    if options is not None:
        match = re.fullmatch(r"(?:Answer\s*:\s*)?([A-Z])[.)]\s*(.+)", text.strip(), re.IGNORECASE | re.DOTALL)
        if match:
            letter = match.group(1).upper()
            if letter in allowed:
                index = ascii_uppercase.index(letter)
                normalize = lambda value: " ".join(value.split())
                if index < len(options) and normalize(match.group(2)) == normalize(str(options[index])):
                    return letter
    return None


def select_rows(dataset, per_category, seed):
    """분야별로 동일한 수의 문제를 뽑고 분야를 번갈아 배치한다."""
    groups = defaultdict(list)
    for row in dataset:
        groups[row["category"]].append(row)
    rng = random.Random(seed)
    samples = []
    for category in sorted(groups):
        rows = sorted(groups[category], key=lambda row: row["question_id"])
        if len(rows) < per_category:
            raise ValueError(f"{category}: 표본 수가 전체 문항 수보다 많습니다.")
        samples.append(rng.sample(rows, per_category))
    return [row for batch in zip(*samples) for row in batch]


def score_row(row, response):
    """모델 답변을 추출하고 공식 정답과 비교한다."""
    raw = response["message"]["content"]
    prediction = extract_answer(raw, len(row["options"]), row["options"])
    # 정답 여부와 별도로 문자 하나만 출력하라는 지시를 지켰는지 기록한다.
    letter_only = raw.strip() in ascii_uppercase[:len(row["options"])] and len(raw.strip()) == 1
    gold = row["answer"]
    if ascii_uppercase[row["answer_index"]] != gold:
        raise ValueError(f"정답 필드 불일치: {row['question_id']}")
    return {"question_id": row["question_id"], "category": row["category"],
            "prompt": build_prompt(row), "answer": gold, "prediction": prediction,
            "raw_response": raw, "letter_only": letter_only, "status": "unparsed" if prediction is None else "ok",
            "correct": prediction == gold, "api_response": response}


def summarize(records):
    """전체 및 분야별 정답률을 계산하고 API 오류와 파싱 실패를 따로 집계한다."""
    def metrics(rows):
        total = len(rows)
        correct = sum(r["correct"] for r in rows)
        errors = sum(r["status"] == "api_error" for r in rows)
        return {"total": total, "correct": correct, "accuracy": correct / total if total else None,
                "api_errors": errors, "unparsed": sum(r["status"] == "unparsed" for r in rows),
                "format_violations": sum(r.get("letter_only") is False for r in rows)}
    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    return {**metrics(records), "by_category": {key: metrics(rows) for key, rows in sorted(groups.items())}}


def write_json(path, value):
    """한글을 유지하는 JSON 파일을 저장한다."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    """데이터셋을 로딩하고 평가를 실행한 뒤 실험 결과를 저장한다."""
    parser = argparse.ArgumentParser(description="MMLU-Pro 고정 표본 평가")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--per-category", type=int, default=5)
    parser.add_argument("--limit", type=int, help="초기 검산용 최대 문항 수")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--inspect", action="store_true", help="추론 없이 첫 문항과 데이터 구조 확인")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results",
                        help="평가 결과의 상위 저장 경로")
    args = parser.parse_args()
    if args.per_category < 1 or (args.limit is not None and args.limit < 1):
        parser.error("문항 수는 1 이상이어야 합니다.")
    # 데이터셋 로딩 라이브러리는 실제 실행 시에만 가져온다.
    from datasets import load_dataset
    dataset = load_dataset(DATASET, split="test", revision=args.revision)
    rows = select_rows(dataset, args.per_category, args.seed)
    if args.limit is not None:
        rows = rows[:args.limit]
    if args.inspect:
        print(json.dumps({"columns": dataset.column_names, "total": len(dataset),
                          "categories": dict(Counter(dataset["category"])),
                          "sample": rows[0], "prompt": build_prompt(rows[0])}, ensure_ascii=False, indent=2))
        return
    # 같은 이름의 실험을 덮어쓰지 않도록 실행마다 별도 폴더를 생성한다.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    model_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", args.model)
    out = args.output_root.resolve() / "mmlu_pro" / f"{stamp}_{model_name}"
    out.mkdir(parents=True, exist_ok=False)
    settings = {"temperature": 0.0, "seed": args.seed, "num_ctx": 4096, "num_predict": 32, "keep_alive": "10m"}
    # 실제 문항과 정답을 보존해 같은 표본 및 프롬프트를 검산할 수 있도록 한다.
    write_json(out / "sample.json", rows)
    sample_hash = hashlib.sha256((out / "sample.json").read_bytes()).hexdigest()
    write_json(out / "config.json", {"model": args.model, "dataset": DATASET, "revision": args.revision,
              "split": "test", "dataset_fingerprint": dataset._fingerprint, "sample_sha256": sample_hash,
              "per_category": args.per_category, "limit": args.limit, "question_ids": [r["question_id"] for r in rows],
              "settings": settings, "protocol": "zero-shot direct answer; letter or exact option text parsing v2"})
    records = []
    # 문항마다 별도 API 요청을 보내 이전 문제의 대화 기록이 섞이지 않게 한다.
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for i, row in enumerate(rows, 1):
            try:
                response = chat(build_prompt(row), model=args.model, **settings)
            except RuntimeError as exc:
                record = {"question_id": row["question_id"], "category": row["category"],
                          "prompt": build_prompt(row), "answer": row["answer"], "prediction": None,
                          "status": "api_error", "correct": False, "error": str(exc)}
            else:
                record = score_row(row, response)
            records.append(record)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            print(f"[{i}/{len(rows)}] ID={record['question_id']} | 예측={record['prediction']} | 정답={record['answer']} | {record['status']} | {record['correct']}", flush=True)
            # 연결 오류를 점수로 오인하지 않도록 첫 오류에서 평가를 중단한다.
            if record["status"] == "api_error":
                break
    summary = summarize(records)
    summary["complete"] = len(records) == len(rows) and summary["api_errors"] == 0
    summary["planned_total"] = len(rows)
    if not summary["complete"]:
        summary["accuracy"] = None
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"결과 저장 위치: {out}")
    if not summary["complete"]:
        raise SystemExit("평가가 완료되지 않았습니다. API 오류를 확인한 후 재실행하세요.")


# 직접 실행할 때만 평가를 시작한다.
if __name__ == "__main__":
    main()
