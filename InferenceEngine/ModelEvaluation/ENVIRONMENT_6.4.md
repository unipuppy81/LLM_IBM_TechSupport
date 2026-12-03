### 6.4 Integrated Pipeline Smoke Test

| Field | Value |
|---|---|
| Run ID | `20261203T152443_693891Z` |
| Run Date | 2026-12-04 (KST) |
| Model Tag | `qwen2.5:7b-instruct-q4_K_M` |
| Model Digest / GPU Placement | 통합 실행 `manifest.json` 참조 (값 직접 확인 필요) |
| Evaluation Mode | both, limit=3 |
| MMLU-Pro | 3/3 (100%) |
| HumanEval | 2/3 (66.67%) |
| API Errors / Unparsed / Runner Errors / Timeout | 0 / 0 / 0 / 0 |
| Integrated Status | PASSED |
| Run Command | `python InferenceEngine/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --limit 3` |
| Results Path | `results/integrated/20261203T152443_693891Z_qwen2.5_7b-instruct-q4_K_M/` |

- 기존 8개 전체 표본 평가의 검산 및 비교 조건 12/12 PASS.
- 통합 실행기의 실제 Smoke Test가 완료되었고 기존 7B의 첫 3문항씩 채점 결과와 일치하였다.
- 실행 전후 모델 정보, Git 상태, Docker 이미지, 스크립트 해시 및 GPU 상태는 `manifest.json`에서 확인한다.
- 기존 8개 평가의 실행 시점 모델 digest는 기록 누락으로 소급 확인할 수 없다.
- Smoke Test는 전체 표본 재평가가 아니며, 기존 벤치마크 점수를 유지한다.
- 상세 분석: [RESULTS.md](./RESULTS.md).
