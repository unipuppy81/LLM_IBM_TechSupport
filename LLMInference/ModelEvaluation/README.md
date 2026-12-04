# Model Evaluation

## 1. Overview

Ollama를 이용해 소형 LLM을 구동하고, MMLU-Pro와 HumanEval을 통해 모델의 응답 품질을 정량적으로 평가한다. 모델에 종속되지 않는 Evaluation Pipeline을 구축하여 이후 모델 크기 및 양자화 비교에 재사용한다.

## 2. Objectives

- Ollama의 모델 구동 방식과 REST API 사용법을 이해한다.
- MMLU-Pro와 HumanEval의 데이터셋 구조, 프롬프트 구성, 채점 방식을 이해한다.
- 문항별 추론 및 채점을 자동화하고 Accuracy와 Pass@1을 계산한다.
- Qwen2.5-1.5B-Instruct FP16으로 평가 파이프라인을 검증하고 기준선(Baseline)을 확보한다.
- 동일한 양자화 형식에서 1.5B, 7B, 14B 모델의 평가 결과를 비교한다.

## 3. Benchmarks

| Benchmark | 평가 대상 | 평가 방법 | Metric |
|---|---|---|---|
| MMLU-Pro | 분야별 지식 및 추론 능력 | 객관식 응답에서 선택지를 추출하고 정답과 비교 | Accuracy |
| HumanEval | Python 함수 구현 능력 | 생성한 코드를 격리 환경에서 단위 테스트로 검증 | Pass@1 |

- **Accuracy** = 정답 문항 수 / 전체 평가 문항 수
- **Pass@1** = 문제당 코드 1개를 생성했을 때 모든 제공 테스트를 통과한 문제 수 / 전체 평가 문제 수

선지 추출 실패, 코드 문법 오류, 테스트 실패 및 코드 실행 시간 초과는 별도 유형으로 기록한다. API 호출 실패나 채점 인프라 오류는 모델 오답과 구분하며, 미완료 실행을 정상 평가 결과로 보고하지 않는다.

## 4. Evaluation Pipeline

```mermaid
flowchart TD
    A[MMLU-Pro] --> C[Dataset Loader]
    B[HumanEval] --> C
    C --> D[Fixed Sample]
    D --> E[Prompt Builder]
    E --> F[Ollama API]
    F --> G[Response Parser]
    G --> H[MMLU-Pro Answer Scorer]
    G --> I[HumanEval Isolated Test Runner]
    H --> J[Result Logger]
    I --> J
    J --> K[Metrics and Analysis]
```

동일 평가 스크립트에 모델 태그를 인자로 전달한다. 평가 문항, 프롬프트, 생성 설정, 채점 규칙을 고정하여 모델별 결과를 비교한다.

## 5. Experiment Design

| Experiment | Model | Precision | Purpose |
|---|---|---|---|
| Baseline | Qwen2.5 1.5B Instruct | FP16 | 파이프라인 구현 및 기준선 확보 |
| Size comparison | Qwen2.5 1.5B Instruct | Q4_K_M | 모델 크기 비교 기준 |
| Size comparison | Qwen2.5 7B Instruct | Q4_K_M | 모델 크기별 품질 비교 |
| Size comparison | Qwen2.5 14B Instruct | Q4_K_M | 모델 크기별 품질 비교 |

1.5B FP16과 7B/14B Q4_K_M의 점수 차이를 모델 크기만의 영향으로 해석하지 않는다. 모델 크기 비교는 Q4_K_M으로 통일하고, 동일 모델의 FP16·Q8_0·Q4_K_M 비교는 후속 Model Quantization 실험에서 수행한다. 14B 실행 시에는 CPU 오프로딩 여부를 확인한다.

## 6. Workflow and Status

- [x] 하드웨어 및 소프트웨어 환경 확인 (`ENVIRONMENT.md`)
- [x] Ollama 설치 상태 확인 및 1.5B FP16 모델 구동
- [x] MMLU-Pro / HumanEval 데이터셋 및 평가 원리 확인
- [x] 데이터셋 로딩, 프롬프트 구성, 추론, 채점 코드 구현
- [x] 소수 문항에서 자동 채점과 수동 검산 결과 대조
- [x] 고정 표본 평가 및 기준선 저장
- [x] 동일 양자화 조건의 모델 크기 비교 (장비가 허용하는 범위)
- [x] 결과 분석 및 저장된 결과로 지표 재계산

- [x] 실행 8건 및 모델 비교 12쌍의 저장 결과 검증
- [x] 미추출 응답 및 HumanEval 시간 초과 원인 분석
- [x] 통합 실행기 구현 및 실제 3문항씩 Smoke Test (PASSED)

## 7. Directory Structure

```text
InferenceEngine/
└── ModelEvaluation/
    ├── README.md
    ├── ENVIRONMENT.md
    ├── RESULTS.md
    ├── figures/
    ├── scripts/
    │   ├── ollama_client.py
    │   ├── evaluate_mmlu_pro.py
    │   ├── evaluate_humaneval.py
    │   ├── compare_results.py
    │   └── evaluate.py
    └── results/
        ├── mmlu_pro/
        ├── humaneval/
        ├── comparison/
        └── integrated/
```

| Script | Responsibility |
|---|---|
| `ollama_client.py` | Ollama REST API 통신 |
| `evaluate_mmlu_pro.py` | 고정 표본, 선택지 추출 및 정확도 계산 |
| `evaluate_humaneval.py` | Python 코드 생성, Docker 격리 실행 및 Pass@1 계산 |
| `compare_results.py` | 기존 8개 전체 표본 실행의 검산, 조건 비교 및 실패 사례 수집 |
| `evaluate.py` | 기준 조건을 재사용하는 통합 실행, 메타데이터 기록 및 결과 검증 |

## 8. Usage

프로젝트 루트의 PowerShell에서 `.venv`를 활성화하고 실행한다. Python 3.12.10, datasets 5.2.0, Ollama 0.40.19, Docker Desktop을 기준 환경으로 사용했다. 기존 Python 환경이 없는 경우 `python -m pip install datasets==5.2.0`으로 직접 의존성을 설치할 수 있다. 전체 전이 의존성 버전 고정은 별도 작업이다.

```powershell
# Docker 채점기 확인
python InferenceEngine/ModelEvaluation/scripts/evaluate_humaneval.py --self-test

# 기존 전체 표본 결과 검산 (재추론하지 않음)
python InferenceEngine/ModelEvaluation/scripts/compare_results.py

# 통합 Smoke Test (벤치마크별 3문항)
python InferenceEngine/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --limit 3

# 전체 표본 통합 평가 (MMLU-Pro 70, HumanEval 20)
python InferenceEngine/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M

# 특정 벤치마크만 평가
python InferenceEngine/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --benchmark mmlu_pro
```

통합 실행기는 기존 FP16 기준 결과의 설정과 표본을 참조한다. 해당 두 실행 디렉터리와 기준 Docker 이미지 ID를 유지해야 한다. 설치 모델 태그를 정확히 지정하고, Ollama 서버 및 HumanEval용 Docker 엔진을 실행한다. `compare_results.py`의 기본 비교 대상은 기존 전체 표본 실행 8개이며 새 실행을 자동 추가하지 않는다. `evaluate.py`는 신규 실행의 기준 조건 비교에 검산 함수를 재사용한다.

## 9. Results and Artifacts

| Model / Precision | MMLU-Pro (70) | HumanEval (20) |
|---|---:|---:|
| 1.5B FP16 | 27.14% | 50% |
| 1.5B Q4_K_M | 12.86% | 40% |
| 7B Q4_K_M | 50% | 80% |
| 14B Q4_K_M | 60% | 80% |

![모델별 벤치마크 결과](figures/benchmark_scores.png)

7B Q4_K_M은 100% GPU 적재를 확인했으며, 14B는 36% CPU / 64% GPU 혼합 적재였다. 현재 장비에서 7B는 후속 로컬 실험 후보이다. 통제된 속도·최대 VRAM 비교는 미수행이다.

| Artifact | Content |
|---|---|
| [ENVIRONMENT.md](ENVIRONMENT.md) | 실험 환경 및 실행 조건 |
| [RESULTS.md](RESULTS.md) | 전체 표, 그래프 7종, 실패 원인 및 검증 결과 |
| `config.json` | 실행별 평가 설정 및 표본 ID |
| `sample.json` | 평가 문항 |
| `predictions.jsonl` | 원본 응답, 추출 결과 및 채점 기록 |
| `summary.json` | 벤치마크별 점수 및 오류 집계 |
| [VERIFICATION.md](results/comparison/20261203T151553_442998Z/VERIFICATION.md) | 기존 8개 평가 및 12쌍 조건 검증 |
| `comparison.json`, `failure_cases.json` | 검증 상세 및 실패 기록 |
| [INTEGRATED_RESULTS.md](results/integrated/20261203T152443_693891Z_qwen2.5_7b-instruct-q4_K_M/INTEGRATED_RESULTS.md) | 통합 Smoke Test 결과 |
| `manifest.json`, 벤치마크별 로그 | 통합 실행 메타데이터 및 출력 |

## 10. Completion and Limitations

- 전체 표본 8개 실행 완료, 저장 결과 검산 8/8 및 조건 비교 12/12 PASS.
- 미추출 응답 9건, HumanEval 일반 실패 29건 및 timeout 1건 분석 완료. 기존 점수와 채점 규칙은 유지한다.
- 2026-12-04 (KST) 통합 Smoke Test PASSED: 7B Q4_K_M, MMLU-Pro 3/3, HumanEval 2/3. 기존 7B의 첫 3문항씩 채점 결과와 일치한다.
- 통합 실행기는 실행 전후 모델 digest, Git 상태, 스크립트 해시, Docker 이미지 및 CPU/GPU 정보를 수집한다. 개별 과거 실행에 누락된 digest는 소급 검증할 수 없다.
- 통합 실행의 실제 전체 90문항 재실행은 미수행이다. Smoke Test는 기존 전체 표본 평가를 대체하지 않는다.
- 표본 점수는 공식 전체 벤치마크 점수가 아니다. Docker 기본 검산은 완전한 보안 격리를 보장하지 않는다.

다음 기술 주제는 **Model Quantization**이다. 1.5B Q8_0을 추가하여 FP16·Q8_0·Q4_K_M을 동일 조건에서 비교하고, 통제된 추론 시간 및 메모리 측정으로 확장한다. 기존 기준 평가와 파서 정책은 유지한다.

## References

- [Ollama Qwen2.5](https://ollama.com/library/qwen2.5)
- [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro)
- [HumanEval](https://github.com/openai/human-eval)
