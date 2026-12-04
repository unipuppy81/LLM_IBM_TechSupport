# Model Evaluation — Results

## 1. 실험 목적

Ollama에서 Qwen2.5-Instruct 모델의 지식·추론 및 코드 생성 성능을 측정한다.
동일 모델의 FP16과 Q4_K_M을 비교하고, Q4_K_M으로 정밀도를 통일하여 모델 크기에 따른 성능 변화를 관찰한다.

## 2. 실험 조건

- 측정 기간: 2026-12-03 ~ 2026-12-04 (KST)
- GPU: NVIDIA GeForce RTX 3060 Ti 8 GiB
- CPU: AMD Ryzen 5 5600G (6 cores, 12 threads)
- RAM: 31.87 GiB
- Ollama: 0.40.19
- MMLU-Pro: test split, 14개 분야별 5문항, 총 70문항, zero-shot direct answer
- HumanEval: test split, 20문항, 문항당 1회 생성, Docker 격리 채점
- 기준 설정: sampling seed 42, generation seed 42, temperature 0, num_ctx 4096 (실행 간 설정 동일성 검증 PASS)
- 출력 예산: MMLU-Pro 32 tokens, HumanEval 512 tokens (실제 config.json 대조 필요)
- MMLU-Pro는 추출 실패를 오답으로 처리한다.
- 실행별 실제 설정, 데이터셋 revision, sample hash, 모델 digest, 채점 정책 및 Docker 이미지 digest는 결과 파일에서 대조한다.

## 3. 최종 측정 결과 및 모델별 벤치마크

| Model | Precision | MMLU-Pro Accuracy | HumanEval Pass@1 |
|---|---|---:|---:|
| Qwen2.5 1.5B | FP16 | 27.14% (19/70) | 50% (10/20) |
| Qwen2.5 1.5B | Q4_K_M | 12.86% (9/70) | 40% (8/20) |
| Qwen2.5 7B | Q4_K_M | 50.00% (35/70) | 80% (16/20) |
| Qwen2.5 14B | Q4_K_M | 60.00% (42/70) | 80% (16/20) |

![모델별 MMLU-Pro Accuracy 및 HumanEval Pass@1](figures/benchmark_scores.png)

*그림 1. MMLU-Pro 70문항, HumanEval 20문항 표본의 모델별 점수. 두 지표는 평가 대상이 달라 서로 직접 우열을 비교하지 않는다.*

모든 실행에서 API 오류는 0건이었다. HumanEval의 runner error 및 코드 추출 실패는 모두 0건이었다. 14B에서 HumanEval/108이 timeout으로 기록되었다.

### MMLU-Pro 분야별 정확도

| Category | 1.5B FP16 | 1.5B Q4_K_M | 7B Q4_K_M | 14B Q4_K_M |
|---|---:|---:|---:|---:|
| Biology | 20% | 20% | 100% | 100% |
| Business | 20% | 0% | 60% | 80% |
| Chemistry | 20% | 20% | 80% | 60% |
| Computer Science | 80% | 40% | 60% | 80% |
| Economics | 40% | 20% | 20% | 20% |
| Engineering | 20% | 0% | 60% | 60% |
| Health | 40% | 20% | 40% | 80% |
| History | 0% | 0% | 40% | 80% |
| Law | 20% | 0% | 0% | 20% |
| Math | 20% | 20% | 20% | 20% |
| Other | 0% | 0% | 60% | 80% |
| Philosophy | 60% | 40% | 60% | 80% |
| Physics | 40% | 0% | 40% | 40% |
| Psychology | 0% | 0% | 60% | 40% |

각 분야 5문항 기준으로 한 문항의 차이는 20%p에 해당한다.

### MMLU-Pro 응답 형식 (Instruction Following)

| Model / Precision | Format Violations | Format Compliance | Unparsed | Parsing Success |
|---|---:|---:|---:|---:|
| 1.5B FP16 | 43/70 | 38.57% | 0 | 100% |
| 1.5B Q4_K_M | 66/70 | 5.71% | 5 | 92.86% |
| 7B Q4_K_M | 0/70 | 100% | 0 | 100% |
| 14B Q4_K_M | 8/70 | 88.57% | 4 | 94.29% |

![출력 형식 준수율 및 파싱 성공률](figures/instruction_following.png)

*그림 2. 정답 알파벳만 출력하라는 지시의 준수율 및 응답 추출 성공률.*

- 7B는 모든 문항에서 지정된 출력 형식을 준수했으며, 14B보다 형식 준수율이 높았다.
- 1.5B Q4_K_M은 FP16보다 형식 준수율이 32.86%p 낮았다.
- 형식 준수와 정답 여부는 별도 지표다. 형식을 위반해도 선택지가 명확하게 추출되면 채점 대상이 된다.
- 여기서 Instruction Following은 단일 출력 형식 지시의 준수율이며, 일반적인 지시 수행 능력 전체를 나타내지 않는다.

### HumanEval 실패 유형

| Model / Precision | Passed | Failed | Timeout |
|---|---:|---:|---:|
| 1.5B FP16 | 10 | 10 | 0 |
| 1.5B Q4_K_M | 8 | 12 | 0 |
| 7B Q4_K_M | 16 | 4 | 0 |
| 14B Q4_K_M | 16 | 3 | 1 |

## 4. GPU 메모리 및 CPU Offloading

| Model / Precision | Weight download size | Loaded size | GPU / CPU | Context | Total VRAM snapshot | VRAM usage |
|---|---:|---:|---|---:|---:|---:|
| 1.5B FP16 | 3.1 GB | 3.3 GB | 100% / 0% | 4096 | 5460 MiB | 66.65% |
| 1.5B Q4_K_M | 986 MB | 미확인 | 미확인 | 미확인 | 미확인 | 미확인 |
| 7B Q4_K_M | 4.7 GB | 4.8 GB | 100% / 0% | 4096 | 7010 MiB | 85.57% |
| 14B Q4_K_M | 9.0 GB | 10.0 GB | 64% / 36% | 4096 | 7732 MiB | 94.38% |

![GPU 전체 메모리 사용량](figures/gpu_memory.png)

*그림 3. 전체 VRAM 8192 MiB 대비 관측 시점의 GPU 메모리 사용량. 미측정한 1.5B Q4_K_M은 그래프에서 제외했다.*

![CPU 및 GPU 적재 비율](figures/cpu_gpu_offloading.png)

*그림 4. `ollama ps`에서 확인한 CPU/GPU 적재 비율. 미측정한 1.5B Q4_K_M은 그래프에서 제외했다.*

- `ollama ps`에서 확인한 적재 비율이며 연산 시간 비율이 아니다.
- VRAM은 다른 프로그램을 포함한 GPU 전체 사용량 스냅샷이다. 최대 VRAM 및 모델 단독 사용량과 구분한다.
- FP16은 초기 환경 확인 시점, 7B와 14B는 평가 직후 측정한 값이다.
- 7B는 GPU 전량 적재, 14B는 CPU/GPU 혼합 적재가 관찰되었다.
- 통제된 추론 속도, TTFT, TPOT, 처리량 및 최대 VRAM은 이번 실험에서 비교하지 않았다.

## 5. 분석

### 5.1 양자화 비교: 1.5B FP16 vs Q4_K_M

| Metric | FP16 | Q4_K_M | Change (Q4 − FP16) |
|---|---:|---:|---:|
| Weight download size | 3.1 GB | 986 MB | 약 68% 감소 |
| MMLU-Pro Accuracy | 27.14% | 12.86% | −14.29%p |
| HumanEval Pass@1 | 50% | 40% | −10%p |
| Format Compliance | 38.57% | 5.71% | −32.86%p |
| MMLU-Pro Unparsed | 0 | 5 | +5 |


- 다운로드 가중치 용량 약 68% 감소.
- MMLU-Pro 19/70 → 9/70, 14.29%p 하락.
- HumanEval 10/20 → 8/20, 10%p 하락.
- 출력 형식 준수율 38.57% → 5.71%.
- HumanEval/62는 FP16에서 실패했지만 Q4_K_M에서 통과했다.
- 추출 실패 5건 중 3건은 응답의 첫 선택지가 정답과 일치했다. 원본 채점 점수는 유지하고 수동 판독 참고값은 §8에 분리했다.

### 5.2 모델 크기 비교: Q4_K_M 고정

![모델 크기별 벤치마크 점수 변화](figures/model_size_comparison.png)

*그림 5. Q4_K_M 모델 간 성능 변화. 가로축은 세 모델의 범주이며, 선은 관측값을 연결한 것으로 중간 모델의 성능을 예측하지 않는다.*

| Model Size Change | MMLU-Pro Accuracy | HumanEval Pass@1 |
|---|---:|---:|
| 1.5B → 7B | +37.14%p | +40%p |
| 7B → 14B | +10.00%p | 0%p |
| 1.5B → 14B | +47.14%p | +40%p |


- 1.5B → 7B: MMLU-Pro +37.14%p, HumanEval +40%p.
- 7B → 14B: MMLU-Pro +10%p, HumanEval 0%p.
- 7B와 14B의 문항 ID 및 순서는 두 벤치마크의 콘솔 로그에서 일치함을 확인했다.
- MMLU-Pro 7B/14B 문항별 비교: 둘 다 정답 32건, 7B만 정답 3건, 14B만 정답 10건, 둘 다 오답 처리 25건.
- HumanEval 7B/14B 문항별 비교: 둘 다 통과 15건, 7B만 통과 1건, 14B만 통과 1건, 둘 다 미통과 3건.
- HumanEval/26은 14B에서 새로 통과했으며 HumanEval/154는 14B에서 실패했다.
- 같은 Q4_K_M 모델 사이에도 모델 학습 및 아키텍처 차이가 있을 수 있으므로 파라미터 수만의 인과 효과를 증명하는 실험은 아니다.

### 5.3 현재 하드웨어에서의 모델 선택

| Criterion | Candidate | Evidence |
|---|---|---|
| MMLU-Pro 정확도 | 14B Q4_K_M | 60% (42/70) |
| HumanEval Pass@1 | 7B / 14B Q4_K_M | 각각 80% (16/20) |
| 출력 형식 준수율 | 7B Q4_K_M | 100% (70/70) |
| GPU 전량 적재와 평가 품질의 균형 | 7B Q4_K_M | 100% GPU, MMLU-Pro 50%, HumanEval 80% |
| 최소 다운로드 용량 | 1.5B Q4_K_M | 986 MB |
| 속도 및 최대 VRAM | 판단 보류 | 통제된 측정 없음 |

**후속 로컬 실험 후보: Qwen2.5 7B Q4_K_M.**


현재 표본과 하드웨어 조건에서 7B Q4_K_M은 100% GPU 적재, HumanEval 80%, MMLU-Pro 50%, 응답 형식 준수율 100%를 기록했다. 14B는 MMLU-Pro 60%로 더 높지만 CPU 오프로딩이 필요하고 HumanEval 점수는 동일하다. 따라서 후속 로컬 실험의 실용적인 후보로 7B를 검토할 수 있다. 추론 속도나 실제 서비스 품질의 우위는 아직 측정하지 않았다.

## 6. 원본 결과 경로

`InferenceEngine/ModelEvaluation/` 기준 상대 경로.

| Model / Precision | MMLU-Pro | HumanEval |
|---|---|---|
| 1.5B FP16 | `results/mmlu_pro/20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16/` | `results/humaneval/20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16/` |
| 1.5B Q4_K_M | `results/mmlu_pro/20261203T144221_830102Z_qwen2.5_1.5b-instruct-q4_K_M/` | `results/humaneval/20261203T144545_599623Z_qwen2.5_1.5b-instruct-q4_K_M/` |
| 7B Q4_K_M | `results/mmlu_pro/20261203T144828_765004Z_qwen2.5_7b-instruct-q4_K_M/` | `results/humaneval/20261203T145118_568843Z_qwen2.5_7b-instruct-q4_K_M/` |
| 14B Q4_K_M | `results/mmlu_pro/20261203T145249_966143Z_qwen2.5_14b-instruct-q4_K_M/` | `results/humaneval/20261203T145625_159031Z_qwen2.5_14b-instruct-q4_K_M/` |

## 7. 한계 및 후속 검증

- [x] 각 벤치마크 내 네 실행의 dataset revision, sample_sha256, generation settings, scoring protocol 일치 확인 (12/12 비교 PASS).
- [x] MMLU-Pro 추출 실패 9건(1.5B Q4_K_M 5건, 14B Q4_K_M 4건)의 원본 응답 검토.
- [ ] 새로운 파서 프로토콜이 필요한 경우 전체 실행의 저장된 응답을 동일하게 재채점한다 (선택적 후속 실험).
- [x] HumanEval/108 timeout 원인 정적 분석: 음수 처리 반복문의 종료 불가능 사례 확인.
- [x] 결과 비교 스크립트 `compare_results.py` 실행 및 검증 완료.
- [x] 공통 평가 실행 스크립트 `evaluate.py` 구축 및 통합 Smoke Test (3+3문항) PASSED.
- [ ] 1.5B Q8_0 추가 평가 및 양자화 실험 확장.
- [ ] 통제된 추론 속도 및 최대 메모리 측정.

본 결과는 사용자 제공 콘솔 로그 및 검증 보고서, 실패 사례 JSON을 바탕으로 정리했다. 사용자 PC의 `compare_results.py` 검증은 PASS였으나, 작성 환경에서 원본 config.json과 predictions.jsonl 전체를 독립 검증하지는 않았다. 표본은 작으며 초기 검산 문항을 포함하므로 공식 전체 벤치마크 점수나 독립적인 최종 테스트 점수로 간주하지 않는다. Docker 기본 채점기 검산은 완료됐으나 완전한 보안 격리를 보장하지 않는다.


## 8. 최종 검증 및 MMLU-Pro 실패 분석

### 8.1 저장 결과 검증

| 항목 | 결과 |
|---|---|
| MMLU-Pro 실행 검산 | 4/4 PASS |
| HumanEval 실행 검산 | 4/4 PASS |
| 모델 쌍 비교 | 12/12 PASS |
| Dataset revision / Sample hash / Generation settings / Scoring protocol | 실행 간 일치 |
| HumanEval Docker image | 실행 간 일치 |
| 평가 실행 당시 모델 digest | config.json에 누락, 확인 불가 |
| 모델 재추론 및 HumanEval 테스트 재실행 | 수행하지 않음 |

검증 명령: `python InferenceEngine/ModelEvaluation/scripts/compare_results.py`.
검증 자료: [VERIFICATION.md](results/comparison/20261203T151553_442998Z/VERIFICATION.md), [failure_cases.json](results/comparison/20261203T151553_442998Z/failure_cases.json). 검증 보고서는 저장된 기록의 내부 일관성 및 채점 결과 검산이다. 누락된 실행 시점 모델 digest 및 GPU 상태까지 보장하지 않는다.

### 8.2 추출 실패 9건 전수 검토

| Model | ID | 응답 첫 선택지 | 데이터셋 정답 | 종료 이유 | 원인 |
|---|---:|---|---|---|---|
| 1.5B Q4_K_M | 6610 | D | B | length | 추가 설명 생성 후 잘림 |
| 1.5B Q4_K_M | 2830 | B | B | stop | 선택지 끝 마침표 차이 |
| 1.5B Q4_K_M | 10478 | A | G | length | 선택지 내용 출력 중 잘림 |
| 1.5B Q4_K_M | 1078 | B | B | length | 선택지 내용 출력 중 잘림 |
| 1.5B Q4_K_M | 10671 | A | A | length | 선택지 내용 출력 중 잘림 |
| 14B Q4_K_M | 3706 | B | B | length | 추가 설명 생성 후 잘림 |
| 14B Q4_K_M | 2186 | I | I | length | 추가 설명 생성 후 잘림 |
| 14B Q4_K_M | 10344 | C | A | length | 추가 설명 생성 후 잘림 |
| 14B Q4_K_M | 8929 | E | H | length | 추가 설명 생성 후 잘림 |

8건은 32개 생성 토큰 한도에 도달했고, 1건(2830)은 선택지 원문과 응답 끝 마침표 차이로 실패했다. 기존 파서는 단일 선택지 또는 실제 선택지 내용과 정확히 일치하는 응답을 인정한다. 첫 선택지만 보면 5건은 데이터셋 정답과 일치하고 4건은 불일치한다. 잘린 설명에서 최종 의도가 바뀌었을 가능성은 확인할 수 없다.

### 8.3 수동 판독 민감도 분석

| Model | 기존 자동 채점 | 미추출 응답 수동 판독 반영 | 변화 |
|---|---:|---:|---:|
| 1.5B FP16 | 19/70 (27.14%) | 19/70 (27.14%) | 0%p |
| 1.5B Q4_K_M | 9/70 (12.86%) | 12/70 (17.14%) | +4.29%p |
| 7B Q4_K_M | 35/70 (50.00%) | 35/70 (50.00%) | 0%p |
| 14B Q4_K_M | 42/70 (60.00%) | 44/70 (62.86%) | +2.86%p |

![파서 정책 민감도](figures/parser_sensitivity.png)

*그림 6. 기존 자동 채점과 미추출 9건의 첫 선택지를 수동 판독한 참고값. 전체 문항을 새 정책으로 재채점한 결과가 아니다.*

기존 점수는 변경하지 않는다. 응답 형식 준수율 역시 유지한다. 향후 별도의 파서 버전으로 문장부호 정규화 및 명시적인 첫 선택지 추출을 검토할 수 있다. 변경 시 모든 모델의 전체 저장 응답을 동일한 규칙으로 재채점하고, 모호하거나 상충하는 답은 별도로 처리한다. 표본 평가에서 관찰된 모델 순위는 수동 판독 후에도 유지됐다.

## 9. HumanEval 실패 분석

### 9.1 오류 유형 집계

| Model | AssertionError | NameError | ValueError | KeyError | Timeout | 합계 |
|---|---:|---:|---:|---:|---:|---:|
| 1.5B FP16 | 6 | 3 | 1 | 0 | 0 | 10 |
| 1.5B Q4_K_M | 5 | 5 | 1 | 1 | 0 | 12 |
| 7B Q4_K_M | 4 | 0 | 0 | 0 | 0 | 4 |
| 14B Q4_K_M | 3 | 0 | 0 | 0 | 1 | 4 |
| 합계 | 18 | 8 | 2 | 1 | 1 | 30 |

![HumanEval 오류 유형 분포](figures/humaneval_failure_types.png)

*그림 7. 모델별 실패 및 시간 초과 유형 (각 20문항). 관측된 오류 유형을 집계했으며, 한 코드에 추가 결함이 있을 수 있다.*

| 사례 | 정적 분석 |
|---|---|
| HumanEval/22, /7 (1.5B FP16) | 원래 프롬프트의 typing import 누락. 함수 정의에서 NameError 발생 가능. |
| HumanEval/28 (1.5B Q4_K_M) | 문자열 결합 로직은 요구와 일치하지만 List import 누락. |
| HumanEval/6 (1.5B Q4_K_M) | List import 누락 외에도 그룹별 최대 깊이 대신 여는 괄호마다 깊이를 추가. |
| HumanEval/139 (1.5B Q4_K_M) | 요구 함수명 special_factorial 대신 brazilian_factorial을 정의. 일반 factorial만 계산하는 문제도 존재. |
| HumanEval/26 (7B Q4_K_M) | 중복 발생 원소를 모두 제거해야 하는데 첫 발생 원소는 남김. |
| HumanEval/163, /129 (모든 모델) | 모두 실패. 전자는 한 자리 짝수 범위 및 경계 조건, 후자는 정확한 길이의 사전순 최소 경로 요구 처리에 실패. |

현재 full-function 생성 프로토콜은 원래 import까지 반환하도록 요구한다. 따라서 누락된 import를 자동 삽입하는 것은 평가 정책 변경이며, 현재 Pass@1에는 반영하지 않는다.

### 9.2 HumanEval/108 — 14B Q4_K_M Timeout

생성 코드의 음수 처리 분기:

```python
while n != 0:
    sum_digits += n % -10
    n = (n - n % 10) // 10
```

`n = -1`이면 Python에서 `-1 % 10 == 9`이므로 다음 상태는 `(-1 - 9) // 10 == -1`이다. 반복 상태가 바뀌지 않아 종료 조건에 도달하지 않는다. 예시 입력에도 -1이 포함되어 있다. 이는 코드의 논리적 무한 반복 결함이며, 5초 timeout 기록과 일치한다. 해당 코드를 직접 재실행하지는 않았다. 생성 자체는 144 tokens에서 `done_reason=stop`으로 정상 종료됐다. CPU 오프로딩이나 생성 토큰 한도 때문에 발생한 시간 초과로 해석하지 않는다.

### 9.3 결론 및 조치

- MMLU-Pro 기존 점수와 HumanEval Pass@1은 유지한다.
- 7B/14B의 HumanEval 통과율은 동일하지만 실패 문항 및 유형이 다르다.
- HumanEval/108은 코드 오류로 판단하며 실행 제한 시간을 늘리는 것으로 해결되지 않는다.
- 현재 하드웨어에서 7B Q4_K_M은 GPU 전량 적재 및 관측된 출력 형식 준수율을 근거로 후속 실험 후보로 유지한다. 속도와 최대 VRAM은 아직 통제된 측정이 없다.
- 공통 실행 진입점과 실행 전후 모델 digest 기록 기능을 구축했고 실제 통합 Smoke Test를 통과했다. 기존 결과는 변경하지 않는다.

## 10. 시각화 파일

그래프는 본 문서와 같은 디렉터리의 `figures/`에 PNG로 저장한다. GitHub에서 상대 경로로 표시되며, 표에는 그래프의 원본 수치를 함께 기록한다.

| File | Content |
|---|---|
| `figures/benchmark_scores.png` | 모델별 벤치마크 점수 |
| `figures/model_size_comparison.png` | Q4_K_M 모델 크기별 성능 변화 |
| `figures/gpu_memory.png` | GPU 전체 메모리 스냅샷 |
| `figures/cpu_gpu_offloading.png` | CPU/GPU 적재 비율 |
| `figures/instruction_following.png` | 응답 형식 준수율 및 파싱 성공률 |
| `figures/parser_sensitivity.png` | 미추출 응답 수동 판독 민감도 |
| `figures/humaneval_failure_types.png` | HumanEval 실패 유형 |


## 11. 통합 Evaluation Pipeline 실행 검증

### 11.1 실행 설정 및 결과

| Field | Value |
|---|---|
| Run ID | `20261203T152443_693891Z` |
| Run start | 2026-12-03 15:24:43 UTC / 2026-12-04 00:24:43 KST (Run ID 기준) |
| Model tag | `qwen2.5:7b-instruct-q4_K_M` |
| Benchmark | both |
| Limit | 3 per benchmark |
| Integrated status | PASSED |
| Command | `python InferenceEngine/ModelEvaluation/scripts/evaluate.py --model qwen2.5:7b-instruct-q4_K_M --limit 3` |

| Metric | MMLU-Pro | HumanEval |
|---|---:|---:|
| Samples | 3 | 3 |
| Correct / Passed | 3 | 2 |
| Accuracy / Pass@1 | 100% | 66.67% |
| Incorrect / Failed | 0 | 1 |
| API errors | 0 | 0 |
| Unparsed | 0 | 0 |
| Format violations | 0 | — |
| Runner errors | — | 0 |
| Timeout | — | 0 |
| Complete | true | true |

### 11.2 기존 7B 평가의 첫 3문항과 대조

| Benchmark | ID | 기존 결과 | 통합 실행 결과 |
|---|---|---|---|
| MMLU-Pro | 3463 | C / 정답 | C / 정답 |
| MMLU-Pro | 300 | H / 정답 | H / 정답 |
| MMLU-Pro | 4653 | B / 정답 | B / 정답 |
| HumanEval | HumanEval/163 | failed | failed |
| HumanEval | HumanEval/28 | passed | passed |
| HumanEval | HumanEval/6 | passed | passed |

6개 문항의 채점 결과가 기존 7B 평가와 일치했다. 원본 응답의 바이트 단위 동일성은 비교하지 않았다. 통합 실행 성공은 모든 테스트 문항의 정답을 의미하지 않는다. 신규 점수는 검산용 3문항씩의 결과로, 기존 전체 표본 점수를 변경하거나 합산하지 않는다.

### 11.3 실행 기록

| Artifact | Relative path |
|---|---|
| Integrated run | `results/integrated/20261203T152443_693891Z_qwen2.5_7b-instruct-q4_K_M/` |
| MMLU-Pro run | `results/mmlu_pro/20261203T152500_763958Z_qwen2.5_7b-instruct-q4_K_M/` |
| HumanEval run | `results/humaneval/20261203T152529_672682Z_qwen2.5_7b-instruct-q4_K_M/` |

[통합 실행 보고서](results/integrated/20261203T152443_693891Z_qwen2.5_7b-instruct-q4_K_M/INTEGRATED_RESULTS.md) 및 동일 디렉터리의 `manifest.json`에서 실행 전후 모델 digest, Git 정보, 스크립트 해시, Docker 이미지, GPU 스냅샷, 하위 실행 설정 검증 결과를 확인할 수 있다. 사용자 콘솔 출력에서 PASSED를 확인했으나 실제 manifest 내용 및 수집된 값은 이 문서 작성 시 직접 확인하지 않았다. GPU 조회 실패 등 비치명적 경고가 남아 있을 수 있다.

### 11.4 완료 판단 및 후속 실험

| Completion criterion | Status |
|---|---|
| 개별 평가 스크립트 및 기준선 | 완료 |
| 모델 크기 비교 및 결과 시각화 | 완료 |
| 기존 실행 조건/점수 검산 | 완료 |
| 실패 사례 분석 | 완료 |
| 통합 실행기 구현 및 실제 Smoke Test | 완료 |
| 통합 실행기 전체 90문항 재실행 | 미수행 (검산 범위 외) |
| 모델 digest 과거 실행 소급 검증 | 불가 (당시 기록 누락) |
| Q8_0 및 통제된 성능/메모리 실험 | 후속 Model Quantization |

Model Evaluation의 기준선 구축 및 통합 실행 경로 검증을 완료했다. 이후 Model Quantization에서는 동일한 평가 프로토콜을 사용하여 FP16·Q8_0·Q4_K_M을 비교하고, 생성 속도 및 최대 VRAM을 별도로 측정한다.
