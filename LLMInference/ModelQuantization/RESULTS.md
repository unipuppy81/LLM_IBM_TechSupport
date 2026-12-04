# Model Quantization — Results

## 1. Experiment Summary

- 대상: Qwen2.5-1.5B-Instruct FP16 / Q8_0 / Q4_K_M
- 엔진: Ollama
- 실험 환경: RTX 3080 Ti, 12 GiB, Power Limit 200 W
- 비교 범위: RTX 3060 Ti의 8 GiB 한도를 참고한 1.5B 구성. 이전 [Model Evaluation](../ModelEvaluation/RESULTS.md)의 다른 장비 측정값은 본 비교에 포함하지 않는다.
- 평가 및 환경: [README.md](./README.md), [ENVIRONMENT.md](./ENVIRONMENT.md)

## 2. Quality Evaluation

| Metric | FP16 | Q8_0 | Q4_K_M |
|---|---|---|---|
| MMLU-Pro Correct / Total | 19/70 | 16/70 | 11/70 |
| Accuracy | 27.14% | 22.86% | 15.71% |
| HumanEval Passed / Total | 10/20 | 10/20 | 8/20 |
| Pass@1 | 50.00% | 50.00% | 40.00% |

![정확도 비교](figures/benchmark_scores.png)

FP16 대비 MMLU-Pro 상대 손실은 Q8_0 15.79%, Q4_K_M 42.11%이다. HumanEval 상대 손실은 각각 0%, 20%이다. 고정 표본 단일 평가이며 전체 벤치마크 성능으로 일반화하지 않는다. Q4_K_M의 MMLU-Pro 형식 준수율은 5.71%, 파싱 실패 4건이며 HumanEval 타임아웃 및 API/Runner 오류는 0건이다. FP16·Q8_0의 세부 오류 지표와 표본 일치 여부는 제공된 요약에서 확인되지 않는다.

![용량 절감과 정확도 상대 손실](figures/quality_size_tradeoff.png)

## 3. Model Size and Memory

| Metric | FP16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| Model size (bytes) | 3,093,682,753 | 1,646,586,434 | 986,061,892 |
| Model size (GB, decimal) | 3.094 | 1.647 | 0.986 |
| FP16 대비 모델 크기 절감률 | 기준 | 46.78% | 68.13% |
| Idle peak VRAM (MiB), median | 1,529 | 1,529 | 1,525 |
| Request peak VRAM (MiB), median | 4,946 | 3,557 | 2,916 |
| Request peak VRAM (MiB), mean | 4,960.8 | 3,558.2 | 2,918.4 |
| Request peak VRAM (MiB), max | 5,001 | 3,582 | 2,928 |
| 전체 단계 최대 관측 VRAM (MiB) | 5,004 | 3,582 | 2,928 |
| Peak − Idle (MiB), median | 3,417 | 2,021 | 1,391 |

![모델 패키지 크기 비교](figures/model_size.png)

![GPU VRAM 비교](figures/vram_usage.png)

모델 패키지 크기는 Ollama `/api/tags`의 값이며 런타임 VRAM과 다르다. VRAM은 전체 GPU 샘플링 값이며 Peak − Idle은 모델 관련 증가량의 근사치이다. 전체 단계 최대 관측값이 모두 8192 MiB 미만이다. 성능 측정기는 GPU 전량 적재와 모델 digest를 검사하는 코드이며 성공 로그가 확인되었다. 개별 `/api/ps` 적재 정보는 제공된 요약에 포함되지 않는다. RTX 3060 Ti의 직접 실측이나 전량 적재를 보장하지 않는다.

## 4. Inference Performance and Energy

본 측정 ID: `20261204T005512_768663Z`. `complete=true`, 정밀도별 5회, 모든 본 측정은 출력 길이 제한(`length`)으로 종료했다. 입력 664개, 출력 256개 토큰이 모든 실행에서 동일하다. 예비 1회 FP16은 본 집계에서 제외한다.

성능 비교 대표값은 **중앙값(median)** 이며, `summary.json`의 `relative_to_fp16_pct`도 중앙값을 기준으로 계산되어 있다. 평균과 표준편차는 반복 변동성 확인용으로 따로 기록한다.

| Metric | FP16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| 본 측정 횟수 | 5 | 5 | 5 |
| 입력 토큰 | 664 | 664 | 664 |
| 출력 토큰 | 256 | 256 | 256 |
| Prefill throughput (tok/s), median | 14,066.31 | 17,331.84 | 15,860.88 |
| Prefill throughput (tok/s), mean | 14,490.73 | 17,208.31 | 15,833.76 |
| Prefill throughput (tok/s), SD | 1,403.02 | 326.32 | 265.85 |
| Decode throughput (tok/s), median | 137.12 | 235.51 | 319.71 |
| Decode throughput (tok/s), mean | 137.41 | 235.41 | 318.49 |
| Decode throughput (tok/s), SD | 0.48 | 2.07 | 5.04 |
| TTFT first text chunk (ms), median | 63.00 | 63.00 | 63.00 |
| TPOT proxy (ms/token), median | 7.29 | 4.29 | 3.13 |
| Wall latency (ms), median | 1,937 | 1,156 | 875 |
| Cold load (ms), median | 2,270.14 | 1,758.62 | 1,727.36 |
| Warm request load (ms), median | 7.66 | 10.55 | 7.83 |
| Request mean GPU power (W), median | 195.93 | 186.67 | 172.54 |
| Request peak GPU power (W), median | 200.28 | 198.59 | 195.82 |
| Request peak GPU power (W), max | 200.57 | 199.92 | 198.29 |
| Request energy (J), median | 377.88 | 214.18 | 148.39 |
| Energy efficiency (tokens/J), median | 0.677 | 1.195 | 1.725 |

![Prefill 및 Decode 처리량](figures/inference_throughput.png)

![TTFT, TPOT, 전체 요청 시간](figures/inference_latency.png)

![GPU 평균 및 피크 전력](figures/power_draw.png)

![GPU 에너지 및 효율](figures/energy_efficiency.png)

- Q8_0은 Prefill이 가장 높고 Q4_K_M은 Decode가 가장 높다. 모든 양자화 단계에서 모든 처리량이 단조 증가하지는 않는다.
- TTFT 중앙값은 모두 63 ms이다. 첫 텍스트 청크 기준이고, 토큰별 타임스탬프가 아니므로 TPOT 역시 근사치이다. 작은 TTFT 차이의 원인을 확정하지 않는다.
- Cold load는 모델 언로드 후 최초 요청의 API load_duration이며 OS 디스크 캐시까지 비운 상태를 의미하지 않는다. 본 측정은 워밍업 이후 요청이다.
- 에너지는 요청 구간 전체 GPU 전력의 적분 추정값이며 로딩용 별도 요청·워밍업·시스템 전체 소비 에너지는 포함하지 않는다. 전력 제한은 설정값으로, 샘플링 최대값이 약간 초과할 수 있다.
- 온도·GPU 사용률 및 실제 샘플링 간격은 제공된 요약 JSON에 집계되어 있지 않다.

## 5. Quantization Error Analysis

합성 FP32 가중치 4096개, 시드 42, 블록 크기 32, FP16 스케일로 텐서 및 블록 단위 대칭 양자화를 비교했다. 정규분포 $N(0,0.1^2)$와 256개 간격으로 ±2.0 이상치를 삽입한 입력을 사용했다. `--self-test`와 전체 수치 실험이 정상 종료했다.

| Format | MAE (normal) | RMSE (normal) | MAE (outliers) | RMSE (outliers) |
|---|---:|---:|---:|---:|
| FP16 | 0.00001398 | 0.00002048 | 0.00001393 | 0.00002045 |
| INT8 Tensor | 0.00075669 | 0.00088039 | 0.00390448 | 0.00451969 |
| INT8 Block | 0.00044220 | 0.00052792 | 0.00085856 | 0.00164286 |
| INT4 Tensor | 0.01406881 | 0.01625448 | 0.06638835 | 0.07814238 |
| INT4 Block | 0.00806940 | 0.00967667 | 0.01499999 | 0.02840443 |

![양자화 복원 오차 비교](figures/quantization_error.png)

| Format | 저장 용량 (B) | 유효 bits/weight | FP16 대비 용량 절감 |
|---|---:|---:|---:|
| FP16 | 8192 | 16.0000 | 0% |
| INT8 Tensor | 4098 | 8.0039 | 49.98% |
| INT8 Block | 4352 | 8.5000 | 46.88% |
| INT4 Tensor | 2050 | 4.0039 | 74.98% |
| INT4 Block | 2304 | 4.5000 | 71.88% |

![합성 가중치 패킹 저장 용량](figures/quantization_storage.png)

| Tensor 대비 Block RMSE 감소율 | INT8 | INT4 |
|---|---:|---:|
| Normal | 40.04% | 40.47% |
| Outliers | 63.65% | 63.65% |

![블록 양자화 복원 오차 감소율](figures/block_error_reduction.png)

- $MAE=\frac{1}{N}\sum_i |w_i-\hat w_i|$, $RMSE=\sqrt{\frac{1}{N}\sum_i(w_i-\hat w_i)^2}$.
- 텐서 양자화는 스케일 1개(2 B), 블록 양자화는 스케일 128개(256 B)를 저장한다. 동일 비트 수에서 블록 방식은 254 B의 추가 저장 비용을 사용한다.
- INT4 Block은 FP16 대비 71.88%의 용량 절감과 INT4 Tensor 대비 이상치 RMSE 63.65% 감소를 기록했다. 스케일의 국소화가 이상치 영향을 제한한다.
- 저장 용량은 스케일과 패킹된 코드의 실제 바이트 수이다. 외부 메타데이터나 파일시스템 오버헤드는 제외한다.
- 실험은 실제 Qwen2.5 가중치 또는 GGUF Q4_K_M 인코더를 대상으로 하지 않는다. 수치 오차와 MMLU-Pro/HumanEval 점수의 인과 관계를 이 결과만으로 확정할 수 없다.

## 6. Quantization Trade-off (동일 장비 FP16 기준)

| Metric | Q8_0 vs FP16 | Q4_K_M vs FP16 |
|---|---:|---:|
| MMLU-Pro Accuracy 변화 (%p) | -4.29 | -11.43 |
| HumanEval Pass@1 변화 (%p) | 0.00 | -10.00 |
| MMLU-Pro 상대 손실률 | 15.79% | 42.11% |
| HumanEval 상대 손실률 | 0.00% | 20.00% |
| Model size 절감률 | 46.78% | 68.13% |
| Prefill 향상률 | 23.22% | 12.76% |
| Decode 향상률 | 71.75% | 133.16% |
| 전체 응답 시간 절감률 | 40.32% | 54.83% |
| Request peak VRAM 절감률 | 28.08% | 41.04% |
| VRAM 증가량 절감률 | 40.85% | 59.29% |
| 평균 전력 절감률 | 4.72% | 11.93% |
| 요청당 GPU 에너지 절감률 | 43.32% | 60.73% |
| 에너지 효율 향상률 | 76.43% | 154.66% |

![정확도와 성능의 Trade-off](figures/quantization_tradeoff.png)

- 절감률 = (FP16 − 비교값) / FP16 × 100. 향상률 = (비교값 − FP16) / FP16 × 100.
- 성능 변화율은 각 정밀도의 5회 중앙값을 비교한다. 정확도 절대 변화(%p)와 상대 손실률(%)을 구분한다.

## 7. Findings and Model Selection

- FP16: 현재 고정 표본에서 MMLU-Pro 최고 점수이며 HumanEval은 Q8_0과 동률이다.
- Q8_0: 모델 패키지 크기 46.78% 감소, Decode 약 1.72배, HumanEval 점수 유지. 현재 표본에서 품질과 효율의 절충 후보이다.
- Q4_K_M: Decode 약 2.33배, GPU 에너지 60.73% 감소, VRAM 증가량 59.29% 감소. 가장 낮은 정확도와 함께 관측되므로 품질 요구조건에 따라 선택한다.

합성 수치 실습에서도 블록별 스케일의 오차 감소 효과와 부가 저장 비용이 관측되었다. 결과는 해당 모델·프롬프트·장비 및 합성 입력의 범위에 한정된다.

## 8. Limitations

- 표본 평가는 전체 벤치마크 점수와 구별한다.
- 이전 RTX 3060 Ti 평가와 RTX 3080 Ti 성능을 직접 섞어 양자화의 효과로 해석하지 않는다.
- 동일 GPU에서도 캐시, 온도, 전력 제한, 백그라운드 부하 및 출력 길이가 결과에 영향을 준다.
- VRAM 및 전력은 샘플링에 따른 관측값이며 순간 피크나 모델 단독 자원 사용량을 보장하지 않는다.

## 9. Raw Results and Reproduction

| Model | Evaluation run IDs / paths | Performance run ID / path |
|---|---|---|
| FP16 | `results/integrated/20261204T002118_398011Z_qwen2.5_1.5b-instruct-fp16` | `results/performance/20261204T005512_768663Z/` |
| Q8_0 | `results/integrated/20261204T002645_692334Z_qwen2.5_1.5b-instruct-q8_0` | `results/performance/20261204T005512_768663Z/` |
| Q4_K_M | `results/integrated/20261204T003428_930434Z_qwen2.5_1.5b-instruct-q4_K_M` | `results/performance/20261204T005512_768663Z/` |

수치 오차 원본: `results/quantization_demo/20261204T011115_654121Z/summary.json`.

성능 및 수치 오차 재현 명령 (프로젝트 루트):

```powershell
python LLMInference/ModelQuantization/scripts/benchmark_performance.py --precision all --repeats 5
python LLMInference/ModelQuantization/scripts/quantization_demo.py
```

성능은 `summary.json`, 정확도 및 수치 오차는 실행 요약값에 기반한다. 요청별 원본 기록, GPU CSV, 개별 예측 및 수치 실습의 원본 바이너리는 직접 대조되지 않았다.
