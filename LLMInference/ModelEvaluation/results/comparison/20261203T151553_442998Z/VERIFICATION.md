# Model Evaluation — Verification

검증 결과: **PASS**

저장된 기록의 오프라인 검산이다. 모델 재추론 및 HumanEval 코드 재실행은 수행하지 않았다.

## 1. 실행별 검산

| Benchmark | Model | Score | 검증 오류 | 참고 사항 |
|---|---|---:|---:|---|
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | 27.14% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 12.86% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| mmlu_pro | `qwen2.5:7b-instruct-q4_K_M` | 50.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| mmlu_pro | `qwen2.5:14b-instruct-q4_K_M` | 60.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | 50.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| humaneval | `qwen2.5:1.5b-instruct-q4_K_M` | 40.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| humaneval | `qwen2.5:7b-instruct-q4_K_M` | 80.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |
| humaneval | `qwen2.5:14b-instruct-q4_K_M` | 80.00% | 0 | 실행 시점 모델 digest가 config.json에 없어 검증할 수 없음 |

## 2. 실행 간 비교 조건

| Benchmark | First | Second | 비교 가능 | 불일치 항목 |
|---|---|---|---|---|
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:1.5b-instruct-q4_K_M` | 예 | — |
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:7b-instruct-q4_K_M` | 예 | — |
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:7b-instruct-q4_K_M` | 예 | — |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |
| mmlu_pro | `qwen2.5:7b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:1.5b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:7b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:7b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |
| humaneval | `qwen2.5:7b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 예 | — |

## 3. 문항별 정오 변화

| Benchmark | First | Second | 둘 다 정답 | First만 정답 | Second만 정답 | 둘 다 오답 처리 |
|---|---|---|---:|---:|---:|---:|
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:1.5b-instruct-q4_K_M` | 6 | 13 | 3 | 48 |
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:7b-instruct-q4_K_M` | 11 | 8 | 24 | 27 |
| mmlu_pro | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:14b-instruct-q4_K_M` | 14 | 5 | 28 | 23 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:7b-instruct-q4_K_M` | 7 | 2 | 28 | 33 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 7 | 2 | 35 | 26 |
| mmlu_pro | `qwen2.5:7b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 32 | 3 | 10 | 25 |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:1.5b-instruct-q4_K_M` | 7 | 3 | 1 | 9 |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:7b-instruct-q4_K_M` | 10 | 0 | 6 | 4 |
| humaneval | `qwen2.5:1.5b-instruct-fp16` | `qwen2.5:14b-instruct-q4_K_M` | 10 | 0 | 6 | 4 |
| humaneval | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:7b-instruct-q4_K_M` | 8 | 0 | 8 | 4 |
| humaneval | `qwen2.5:1.5b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 8 | 0 | 8 | 4 |
| humaneval | `qwen2.5:7b-instruct-q4_K_M` | `qwen2.5:14b-instruct-q4_K_M` | 15 | 1 | 1 | 3 |

## 4. 추출 실패 및 시간 초과

| Benchmark | Model | ID | 상태 | 생성 종료 이유 | 생성 토큰 |
|---|---|---|---|---|---:|
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 6610 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 2830 | unparsed | stop | 17 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 10478 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 1078 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:1.5b-instruct-q4_K_M` | 10671 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:14b-instruct-q4_K_M` | 3706 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:14b-instruct-q4_K_M` | 2186 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:14b-instruct-q4_K_M` | 10344 | unparsed | length | 32 |
| mmlu_pro | `qwen2.5:14b-instruct-q4_K_M` | 8929 | unparsed | length | 32 |
| humaneval | `qwen2.5:14b-instruct-q4_K_M` | HumanEval/108 | timeout | stop | 144 |

원본 응답, 선택지, 생성 코드 및 오류 유형은 `failure_cases.json` 참조. 추출 실패 또는 timeout의 원인은 자동으로 단정하지 않는다.

## 5. 검증 범위와 한계

- 저장 파일의 내부 일관성과 현재 채점/파싱 구현을 검산한다.
- HumanEval의 테스트 통과 여부는 저장된 상태를 재집계한 값이며 실제 코드의 기능을 다시 검증한 것은 아니다.
- 모델 digest 및 평가 시점 GPU 적재 상태 등 기록되지 않은 값은 확인할 수 없다.
- 동일 표본과 설정은 점수 비교의 필요조건이며 모델 크기나 양자화의 인과 효과를 보장하지 않는다.
