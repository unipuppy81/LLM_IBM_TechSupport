# Model Quantization — Environment

## 1. Hardware

| Component | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 Ti |
| VRAM | 12288 MiB |
| GPU Power Limit | 200 W |
| CPU | Intel Core i7-14700 |
| CPU cores / threads | 20 / 28 |
| RAM | 31.77 GiB |
| Driver model | WDDM |

## 2. Software

| Component | Value |
|---|---|
| NVIDIA Driver | 610.88 |
| CUDA UMD Version | 13.3 |
| Python | 3.12.10 |
| Virtual Environment | `.venv` |
| datasets | 5.2.0 |
| Ollama | 0.40.19 |
| Docker CLI | 29.9.3 (build 5457199) |
| Docker Desktop | 4.100.1 (247138) |
| Docker Engine | 29.9.3 (build 70efc0e), linux/amd64 |
| Docker Engine API | 1.56 |
| containerd | 2.4.2 |
| runc | 1.5.3 |
| Docker 동작 확인 | hello-world 실행 성공 |
| Docker Context | desktop-linux |
| HumanEval Docker image | `python:3.12-slim` pull 성공, 기준 repo digest와 pull 출력 일치 (이미지 ID 및 전체 repo digest 집합 미확인) |
| Git HEAD | `2dbe04192100f0c9c0ba78695546385cf200add2` (환경 조회 시점) |
| Ollama endpoint | localhost:11434 (`/api/tags` 응답 확인) |

CUDA UMD Version은 드라이버 보고값이며 CUDA Toolkit 설치 버전이 아니다. 이전 RTX 3060 Ti 환경 및 실행 기록은 [Model Evaluation 환경](../ModelEvaluation/ENVIRONMENT.md)을 참조한다.

## 3. Initial GPU Snapshot

| Field | Value |
|---|---|
| Memory Used / Total | 1393 / 12288 MiB |
| GPU Utilization | 0% |
| Power Draw / Limit | 32 / 200 W |
| Temperature | 54 °C |
| Performance State | P8 |
| Fan | 0% |
| Background | Chrome, Visual Studio, VS Code, Unity, Unity Hub, Edge, NVIDIA Overlay 등 |

단일 초기 스냅샷이다. 제어된 유휴 기준값, 모델 단독 사용량 또는 Peak VRAM으로 간주하지 않는다.

## 4. Model Inventory

`ollama show` 및 `/api/tags`에서 확인한 모델 사양이다. 세 모델 모두 GGUF, qwen2, 1.5B, 최대 모델 컨텍스트 32768, 임베딩 길이 1536이다. 실험 컨텍스트는 4096으로 제한한다.

| Model tag | Actual precision | Full digest | Size (bytes) |
|---|---|---|---:|
| `qwen2.5:1.5b-instruct-fp16` | F16 | `d8035f049126b916d6dd500c31d123e369f9e32867b05001c09c1da56fef739f` | 3,093,682,753 |
| `qwen2.5:1.5b-instruct-q8_0` | Q8_0 | `b19683a34698365318287452c1711a7dd94253eba73c1f834e09a09c2b8d9415` | 1,646,586,434 |
| `qwen2.5:1.5b-instruct-q4_K_M` | Q4_K_M | `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b` | 986,061,892 |

- FP16 digest는 RTX 3060 Ti의 기존 환경 확인 기록과 일치한다. 이전 평가 실행 당시 digest까지 확인된 것은 아니다.
- `/api/tags`의 size는 모델 패키지 크기이며 순수 가중치 텐서 크기 또는 런타임 VRAM이 아니다. `details.runner`는 ggml로 보고되었으나 실행 시 runner와 적재 상태는 요청 기록에 해당한다.

## 5. Experiment Configuration

### 5.1 Quality evaluation (기존 프로토콜)

| Parameter | MMLU-Pro | HumanEval |
|---|---|---|
| Dataset | TIGER-Lab/MMLU-Pro | openai/openai_humaneval |
| Split | test | test |
| Samples | 70 (14개 분야 × 5) | 20 |
| Sampling Seed | 42 | 42 |
| Temperature | 0 | 0 |
| Generation Seed | 42 | 42 |
| Context Size | 4096 | 4096 |
| Max Output Tokens | 32 | 512 |
| Scoring | 기존 선택지 파서 v2 | 기존 Docker 채점, 5초 제한 |
| Dataset Revision / Sample hash | 기존 FP16 config.json에서 검증 | 기존 FP16 config.json에서 검증 |

기존 기준 실행 디렉터리 (`ModelEvaluation/results/` 기준):

- `mmlu_pro/20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16/`
- `humaneval/20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16/`

기준 Docker repo digest: `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` (이전 pull 출력). 정확한 이미지 ID 및 repo digest 집합은 기준 HumanEval config에 기록된다. 현재 환경의 pull 출력에서도 동일 digest가 확인되었다. 이미지 ID 및 전체 repo digest 집합은 제공된 로그에서 확인되지 않았다.

### 5.2 Performance evaluation

| Parameter | Value |
|---|---|
| Run ID | `20261204T005512_768663Z` |
| Concurrent Requests | 1 (스크립트 설계) |
| Context Size | 4096 (스크립트 설정) |
| Temperature / Seed | 0 / 42 (스크립트 설정) |
| Actual Prompt / Output tokens | 664 / 256, 모든 본 측정 동일 |
| Warm-up | 라운드별 모델 언로드 후 cold·warm 요청 각 64토큰 예산 (스크립트 설정) |
| Repetitions | 구성당 5회, 총 15회, 순서 교차 |
| GPU sampling interval | 요청값 100 ms (기본값), 실제 간격은 미확인 |
| Power Limit | 200 W |
| Placement | 전량 적재 검사 포함; 요청별 적재 상태는 미확인 |
| Memory scope | 전체 단계 최대 관측 VRAM 5004 MiB 이하, 8 GiB 참고 한도 이내 |

성능 요약 JSON은 실제 입력/출력 수 및 반복 횟수를 확인하는 근거이다. 그 외 설정은 제공된 실행 명령과 스크립트 설계 기준이며 실행별 원본 config 및 요청 기록의 직접 대조는 미수행이다. 모델별 중앙값을 대표값으로 사용한다. 원본 성능 데이터는 `results/performance/20261204T005512_768663Z/`에 위치한다.

### 5.3 Quantization demo

| Parameter | Value |
|---|---|
| Execution | CPU, Python 3.12.10 |
| Input | 합성 FP32 가중치 4096개 |
| Seed | 42 |
| Normal distribution | 평균 0, 표준편차 0.1 |
| Outlier distribution | 동일 입력의 256개 간격 위치를 ±2.0으로 치환 (16개) |
| Block size | 32 (128개 블록) |
| Quantization | 대칭 INT8 ±127, INT4 ±7 |
| Scale | FP16, 블록당 2바이트 |
| Rounding | nearest ties-to-even |
| Packing | INT8 1 byte/value, INT4 2 values/byte |

기본 인자는 실행 스크립트 기준이다. Self-test 및 전체 실험은 정상 종료했다. 합성 입력이며 실제 모델 가중치를 사용하지 않는다.
