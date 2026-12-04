"""기존 평가기를 재사용하고 양자화 실험 결과를 실험 종류별 폴더에 저장한다."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT.parent / "ModelEvaluation" / "scripts" / "evaluate.py"
MODELS = {
    "fp16": "qwen2.5:1.5b-instruct-fp16",
    "q8_0": "qwen2.5:1.5b-instruct-q8_0",
    "q4_k_m": "qwen2.5:1.5b-instruct-q4_K_M",
}


def build_command(machine, precision, benchmark, limit):
    """기준 평가기의 저장 경로와 실제 장비를 명시한다."""
    command = [sys.executable, str(EVALUATOR), "--model", MODELS[precision],
               "--benchmark", benchmark, "--output-root", str(ROOT / "results")]
    if machine is not None:
        command += ["--machine", machine]
    if limit is not None:
        command += ["--limit", str(limit)]
    return command


def main():
    """정밀도별 평가를 순차 실행하고 오류가 발생하면 중단한다."""
    parser = argparse.ArgumentParser(description="양자화별 정확도 평가")
    parser.add_argument("--machine", choices=("COM1", "COM2"), help="선택적 기존 장비 식별자")
    parser.add_argument("--precision", type=str.lower, choices=["all", *MODELS], default="all")
    parser.add_argument("--benchmark", choices=("both", "mmlu_pro", "humaneval"), default="both")
    parser.add_argument("--limit", type=int, help="각 벤치마크의 검산 문항 수")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("문항 수는 1 이상이어야 합니다.")
    if not EVALUATOR.is_file():
        parser.error(f"기존 통합 평가기를 찾을 수 없습니다: {EVALUATOR}")
    precisions = list(MODELS) if args.precision == "all" else [args.precision]
    for precision in precisions:
        # 대상 모델을 제외한 이 실험의 모델을 언로드하여 동시 적재를 피한다.
        for other in MODELS:
            if other != precision:
                result = subprocess.run(["ollama", "stop", MODELS[other]], capture_output=True,
                                        text=True, encoding="utf-8", errors="replace")
                if result.returncode != 0:
                    print(f"언로드 확인 필요: {MODELS[other]} — {result.stderr.strip()}", file=sys.stderr)
                    return result.returncode
        print(f"{precision} 정확도 평가", flush=True)
        result = subprocess.run(build_command(args.machine, precision, args.benchmark, args.limit))
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
