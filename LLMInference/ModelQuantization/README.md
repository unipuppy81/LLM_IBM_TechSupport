# Model Quantization

## 1. Overview

Qwen2.5-1.5B-Instruct의 FP16, Q8_0, Q4_K_M 표현을 동일한 Ollama 환경에서 비교한다. 양자화에 따른 정확도, 모델 패키지 크기, 추론 처리량, 지연시간, GPU 메모리 및 에너지 효율의 Trade-off를 분석한다. 별도의 합성 가중치 실험에서 정수 양자화와 역양자화의 원리 및 복원 오차를 검증한다.

## 2. Quantization Principles

대칭 정수 양자화에서 비트 수 $b$에 대해 $Q_{max}=2^{b-1}-1$이며, 스케일과 정수 코드는 다음과 같다.

$$s=\frac{\max_i |w_i|}{Q_{max}},\quad q_i=\operatorname{clip}(\operatorname{round}(w_i/s),-Q_{max},Q_{max}),\quad \hat w_i=sq_i$$

구현은 FP16으로 반올림한 스케일로 정수 코드를 계산하며, 영벡터는 코드 0으로 표현한다. INT8은 가중치당 1바이트, INT4는 두 코드를 한 바이트에 패킹한다. 텐서 양자화는 전체 가중치에 하나의 스케일을 적용하고, 블록 양자화는 블록마다 독립적인 스케일을 적용한다. 블록 양자화는 스케일 저장 비용을 늘리는 대신 이상치의 영향을 국소화한다.

실제 GGUF Q8_0 및 Q4_K_M에는 각 포맷의 블록 구조와 혼합 정밀도 구성이 적용된다. 합성 실습의 대칭 INT4/INT8 인코딩은 실제 GGUF 인코더의 재현이 아니다. 가중치 저장 정밀도는 활성값, KV Cache 및 누산 정밀도와 구별한다.

## 3. Experiment Design

| Model tag | Weight format |
|---|---|
| `qwen2.5:1.5b-instruct-fp16` | FP16 |
| `qwen2.5:1.5b-instruct-q8_0` | Q8_0 |
| `qwen2.5:1.5b-instruct-q4_K_M` | Q4_K_M |

- 정확도: [Model Evaluation](../ModelEvaluation/README.md)의 고정 표본 및 평가기를 재사용한다. MMLU-Pro 70문항, HumanEval 20문항으로 구성한다.
- 성능: RTX 3080 Ti, 200 W 제한, 컨텍스트 4096, 모델별 5회 교차 측정. 입력 664토큰 및 출력 256토큰이 모든 본 측정에서 동일하다. 중앙값으로 정밀도별 성능을 비교한다.
- 수치 오차: 시드 42, FP32 합성 가중치 4096개, 블록 크기 32, FP16 스케일. 정규분포와 이상치 포함 입력을 비교한다. CPU 기반 실습이다.

결과는 실험 종류별로 저장하고 실제 실행 장비 정보는 실행 메타데이터에 유지한다. RTX 3080 Ti에서 관측한 8 GiB 이하의 VRAM은 RTX 3060 Ti의 직접 측정값이 아니다. 상세 설정은 [ENVIRONMENT.md](ENVIRONMENT.md)를 참조한다.

## 4. Metrics

| Metric | 산출 기준 |
|---|---|
| MMLU-Pro Accuracy | 정답 수 / 전체 문항 수 |
| HumanEval Pass@1 | 통과 수 / 전체 문항 수 |
| Model size | Ollama `/api/tags`의 패키지 바이트 수 |
| Prefill / Decode Throughput | API 토큰 수 / 해당 duration(초) |
| TTFT | 요청부터 첫 텍스트 청크까지 경과 시간 |
| TPOT proxy | 첫·마지막 텍스트 청크 시간 차 / (생성 토큰 수 − 1) |
| Peak VRAM | GPU 전체 메모리 샘플의 최대값 |
| Delta Peak VRAM | 요청 Peak − 유휴 Peak |
| GPU Energy | 요청 구간 GPU 전력의 적분 추정값 |
| Energy Efficiency | 생성 토큰 수 / GPU Energy |
| MAE / RMSE | 평균 절대오차 / 평균 제곱오차의 제곱근 |
| Effective bits/weight | 스케일 포함 저장 바이트 × 8 / 가중치 수 |

TTFT 및 TPOT는 텍스트 청크 기반 측정이다. GPU 샘플은 장치 전체 사용량이며 짧은 순간 피크를 놓칠 수 있다. GPU 에너지는 시스템 전체 소비 에너지와 구별한다.

## 5. Implementation and Reproduction

```text
ModelQuantization/
├── README.md
├── ENVIRONMENT.md
├── RESULTS.md
├── scripts/
│   ├── evaluate_quantization.py
│   ├── benchmark_performance.py
│   └── quantization_demo.py
├── figures/
└── results/
    ├── mmlu_pro/
    ├── humaneval/
    ├── integrated/
    ├── performance/
    └── quantization_demo/
```

정확도 평가기는 기존 채점 로직을 재사용하고, 성능 측정기는 Ollama Streaming API 및 `nvidia-smi`로 추론과 자원 사용을 동시에 측정한다. 수치 실습은 표준 라이브러리로 정수 패킹 및 복원을 수행한다. 실행별 결과는 고유 실행 ID로 구분한다. 기존 통합 평가의 장비 및 GPU 스냅샷과 성능 평가의 GPU 메타데이터를 보존한다.

프로젝트 루트에서 실행하는 재현 명령:

```powershell
python LLMInference/ModelQuantization/scripts/evaluate_quantization.py --precision all
python LLMInference/ModelQuantization/scripts/benchmark_performance.py --precision all --repeats 5
python LLMInference/ModelQuantization/scripts/quantization_demo.py --self-test
python LLMInference/ModelQuantization/scripts/quantization_demo.py
```

## 6. Results

| Metric | FP16 | Q8_0 | Q4_K_M |
|---|---:|---:|---:|
| MMLU-Pro | 27.14% | 22.86% | 15.71% |
| HumanEval | 50% | 50% | 40% |
| Decode (tokens/s), median | 137.12 | 235.51 | 319.71 |
| VRAM 증가량 (MiB), median | 3417 | 2021 | 1391 |
| GPU 에너지 (J), median | 377.88 | 214.18 | 148.39 |

Q8_0은 품질과 효율의 절충 후보이며, Q4_K_M은 생성 속도와 자원 효율의 개선 폭이 가장 크지만 정확도 손실도 크다. 합성 실습에서 블록 양자화는 텐서 양자화 대비 이상치 포함 RMSE를 INT8 및 INT4 모두 약 63.65% 감소시켰다.

전체 측정값과 그래프, 한계는 [RESULTS.md](RESULTS.md)에 정리한다.

## References

- [Ollama Qwen2.5](https://ollama.com/library/qwen2.5)
- [llama.cpp Tensor Encoding Schemes](https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes)
- [llama.cpp GGML block structures](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)
