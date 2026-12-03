# Model Evaluation — Environment

실험 환경과 평가 조건을 기록한다. 아래 값 중 미확인 항목은 실제 장비에서 확인 후 갱신한다. 평가 설정은 초기 제안값이며 소수 문항 검산 후 확정한다.

## 1. Hardware

| Component | Specification | Status |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3060 Ti | 확인 완료 |
| VRAM | 8192 MiB (8 GiB) | 확인 완료 |
| CPU | AMD Ryzen 5 5600G with Radeon Graphics | 확인 완료 |
| CPU cores / threads | 6 / 12 | 확인 완료 |
| RAM | 31.87 GiB | OS 보고값 |
| Storage (C:) | 사용 651.62 GiB / 가용 301.24 GiB | 조회 시점 기준 |

## 2. Software

| Component | Version / Configuration |
|---|---|
| OS | Microsoft Windows 11 Pro (10.0.26300) |
| NVIDIA Driver | 621.01 |
| CUDA UMD Version | 13.5 (CUDA Toolkit 설치 버전은 미확인) |
| Driver Model | WDDM |
| Python | 3.12.10 |
| pip | 26.3 (`python -m pip` 기준) |
| datasets | 5.2.0 |
| Virtual Environment | `.venv` |
| Ollama | 0.40.19 |
| Inference Runner | llama.cpp (기준 모델) |
| Docker Desktop | 4.100.1 |
| Docker CLI | 29.9.3, build 5457199 |
| Docker Engine | 29.9.3 |
| Docker API Version | 1.56 |
| Docker Context | desktop-linux |
| Docker Server OS/Arch | linux/amd64 |
| containerd | 2.4.2 |
| runc | 1.5.3 |
| Docker Engine Status | 정상 |
| Docker Container Test | hello-world 실행 성공 |
| HumanEval runner image | 미구축 |
| Python dependencies | 전체 버전 고정 예정 |
| Repository | `unipuppy81/LLM_Projects` |
| Project path | `InferenceEngine/ModelEvaluation/` |
| Git commit (환경 확인 시점 HEAD) | `7306369a48270958b394a755edca5aeed6b976ae` |
| Ollama API | `http://localhost:11434/api/chat` |

## 3. Model Configuration

| Model tag | Precision | Purpose |
|---|---|---|
| `qwen2.5:1.5b-instruct-fp16` | FP16 (F16 확인) | Baseline |
| `qwen2.5:1.5b-instruct-q4_K_M` | Q4_K_M | Size comparison |
| `qwen2.5:7b-instruct-q4_K_M` | Q4_K_M | Size comparison |
| `qwen2.5:14b-instruct-q4_K_M` | Q4_K_M | Size comparison |

- 1.5B FP16은 8 GiB GPU에서 기준선을 구축하기 위한 선택이다.
- 7B Q4_K_M은 GPU 적재 여부를 실측한다. 14B Q4_K_M은 CPU 오프로딩이 필요할 것으로 예상되며, 실제 RAM 여유 및 적재 상태를 확인한다.
- 모델별 태그, digest, 실제 quantization 및 CPU/GPU 적재 상태는 실행 시 기록한다.

### Baseline Model Specification

| Parameter | Value |
|---|---|
| Model | Qwen2.5-1.5B-Instruct |
| Model tag | `qwen2.5:1.5b-instruct-fp16` |
| Model ID | `d8035f049126` |
| Architecture | qwen2 |
| Parameters | 1.5B |
| Precision | F16 |
| Max Context Length | 32768 |
| Embedding Length | 1536 |
| Runtime Context Length | 4096 |
| Template Source | go_template |
| Model File Size | 3093682753 bytes (약 3.09 GB) |
| Loaded Model Size (`ollama ps`) | 3.3 GB |
| Processor | 100% GPU |
| Runner | llama.cpp |
| License | Apache 2.0 |

### Local Model Inventory

2026-12-03 `/api/tags` 조회 결과. 기본 태그의 실제 정밀도는 `ollama show`로 확인한다.

| Model tag | Digest | Size (bytes) | Actual precision |
|---|---|---:|---|
| `qwen2.5:1.5b-instruct-fp16` | `d8035f049126b916d6dd500c31d123e369f9e32867b05001c09c1da56fef739f` | 3093682753 | F16 |
| `qwen2.5:7b` | `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e` | 4683087332 | 미확인 |
| `qwen2.5:3b` | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` | 1929912432 | 미확인 |

### GPU Memory Snapshot

- 측정 일시: 2026-12-03 22:51:45 KST
- 전체 VRAM: 8192 MiB
- 사용 VRAM: 5460 MiB (66.65%)
- 가용 VRAM: 2732 MiB
- GPU Utilization: 19%
- GPU Temperature: 37°C

위 VRAM 사용량은 다른 프로세스를 포함한 전체 GPU의 순간 측정값이며, Ollama 단독 또는 최대 VRAM 사용량이 아니다.

### Verification

- [x] 기준 모델 다운로드 및 F16 정밀도 확인
- [x] GPU 전량 적재 확인
- [x] PowerShell REST API 호출 및 응답 확인
- [x] Python Ollama Client 호출 및 응답 확인
- [x] MMLU-Pro 데이터셋 로딩 및 프롬프트 생성
- [ ] MMLU-Pro 추론 및 채점 검산
- [ ] Docker 엔진 연결 및 HumanEval 격리 채점 환경 구축
- [ ] HumanEval 추론 및 채점 검산

## 4. Evaluation Configuration (Draft)

| Parameter | MMLU-Pro | HumanEval |
|---|---|---|
| Dataset | TIGER-Lab/MMLU-Pro | HumanEval |
| Split / Revision | test / `3373e0b32277875b8db2aa555a333b78a08477ea` (스크립트 기본값) | 확정 후 기록 |
| Metric | Accuracy | Pass@1 |
| Smoke test | 소수 문항 | 소수 문항 |
| Fixed sample | 70문항 (분야별 표본) | 20문항 |
| Sampling seed | 42 | 42 |
| Prompt strategy | Zero-shot, 선택지 응답 | Zero-shot, Python 함수 구현 |
| Temperature | 0 | 0 |
| Generation seed | 42 | 42 |
| Context size (`num_ctx`) | 4096 | 4096 |
| Max output tokens (`num_predict`) | 32 | 512 |
| Generations per question | 1 | 1 |
| Scoring | 선택지 일치 | 제공 단위 테스트 전체 통과 |
| Code execution timeout | 해당 없음 | 검산 후 확정 |

표본 ID, 데이터셋 리비전, 프롬프트 템플릿, 생성 설정 및 채점 정책을 실행 결과에서 확인한 후 모델 비교에서 동일하게 유지한다. 고정 seed는 환경이 달라질 때 완전한 출력 일치를 보장하지 않는다. Zero-shot 표본 평가 결과는 공식 전체 평가 결과와 직접 동일시하지 않는다.

HumanEval의 모델 생성 코드는 신뢰할 수 없는 입력으로 취급한다. 네트워크 차단, 호스트 파일 접근 차단, 비특권 실행, CPU·메모리·프로세스 수 제한, 실행 시간 제한을 적용한 격리 환경에서만 채점한다. Docker 사용 자체가 완전한 보안 격리를 보장하는 것은 아니다.

### MMLU-Pro Dataset Verification

| Parameter | Value |
|---|---|
| Test Split | 12032문항 |
| Validation Split | 70문항 |
| Evaluation Split | test |
| Categories | 14 |
| Dataset Format | Parquet |
| Sampling Strategy | 분야별 고정 표본 추출 (각 5문항, 총 70문항) |
| Dataset Loading / Prompt Generation | 확인 완료 (`--inspect`) |
| Inference / Scoring | 미실행 |
| Dataset Revision | `3373e0b32277875b8db2aa555a333b78a08477ea` (스크립트 기본값; 실행 결과에서 확인) |

평가용 70문항은 validation split이 아닌 test split에서 추출한다. MMLU-Pro 설정은 현재 평가 스크립트 기본값이며 검산 후 확정한다. HumanEval 설정은 초안이다.

## 5. Environment Verification

### Common commands

```bash
nvidia-smi
python --version
ollama --version
docker --version
docker info
ollama list
```

### Windows PowerShell (Windows인 경우)

```powershell
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version | Format-List
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | Format-List
Get-CimInstance Win32_ComputerSystem | Select-Object @{Name="RAM_GiB";Expression={[math]::Round($_.TotalPhysicalMemory / 1GB, 2)}} | Format-List
Get-PSDrive -PSProvider FileSystem | Format-Table -AutoSize
python -m pip --version
python -c "import datasets; print(datasets.__version__)"
git rev-parse HEAD
(Invoke-RestMethod http://localhost:11434/api/tags).models | Select-Object name, digest, size | Format-List
docker info --format '{{.ServerVersion}}'
```

### Linux / WSL (해당 환경인 경우)

```bash
uname -a
cat /etc/os-release
lscpu
free -h
df -h .
```

### Baseline model

```bash
ollama pull qwen2.5:1.5b-instruct-fp16
ollama show qwen2.5:1.5b-instruct-fp16
ollama run qwen2.5:1.5b-instruct-fp16
```

모델이 로드된 동안 별도 터미널에서 아래 명령으로 CPU/GPU 적재 상태를 확인한다.

```bash
ollama ps
nvidia-smi
```

`ollama show`의 실제 quantization이 F16인지 확인한다. 실험 기록에는 모델 태그와 `/api/tags`에서 확인한 digest를 남긴다.

## 6. Run Metadata

각 벤치마크 실행 시 모델 정보, 데이터셋, 생성 설정, 채점 정책 및 평가 결과를 기록한다.

### 6.1 MMLU-Pro Baseline Evaluation

#### Run Configuration

| Field | Value |
|---|---|
| Run ID | `20261203T141828_945250Z` |
| Run Date | 2026-12-03 |
| Model | Qwen2.5-1.5B-Instruct |
| Model Tag | `qwen2.5:1.5b-instruct-fp16` |
| Model Digest | `d8035f049126b916d6dd500c31d123e369f9e32867b05001c09c1da56fef739f` (환경 확인 시점) |
| Precision | FP16 |
| GPU / CPU Placement | 기준 환경에서 100% GPU 확인 |
| Git Commit | 평가 실행 시점 미확인 |
| Dataset | TIGER-Lab/MMLU-Pro |
| Dataset Revision | 결과 파일 확인 필요 |
| Evaluation Split | test |
| Evaluation Method | Zero-shot Direct Answer |
| Sampling Seed | 42 |
| Categories | 14 |
| Samples per Category | 5 |
| Total Samples | 70 |
| Temperature | 0 |
| Generation Seed | 42 |
| Context Size | 4096 |
| Max Output Tokens | 32 |
| Scoring | 선택지 일치 여부 |
| Run Command | `python InferenceEngine/ModelEvaluation/scripts/evaluate_mmlu_pro.py` |
| Results Path | `results/mmlu_pro/20261203T141828_945250Z_qwen2.5_1.5b-instruct-fp16/` |

#### Evaluation Results

| Metric | Value |
|---|---:|
| Total Samples | 70 |
| Correct | 19 |
| Incorrect | 51 |
| Accuracy | 27.14% |
| API Errors | 0 |
| Unparsed | 0 |
| Parsing Success Rate | 100% |
| Format Violations | 43 |
| Format Violation Rate | 61.43% |
| Format Compliance | 38.57% |
| Status | Completed |

#### Analysis

- 70문항 모두 정상적으로 추론 및 채점되었다.
- 선택지 추출 실패는 발생하지 않았다.
- 모델의 출력 형식 준수율은 38.57%이다.
- 정답률과 출력 형식 준수율을 별도 지표로 관리한다.
- 분야별 표본이 5문항이므로 일반화에 한계가 있다.
- 초기 파서 검증에 사용한 3문항이 포함되어 있다.
- 공식 전체 벤치마크 점수와 구분한다.
- 이후 모델 비교에서 동일 문항, 프롬프트, 생성 설정 및 채점 정책을 유지한다.

### 6.2 HumanEval Baseline Evaluation

#### Run Configuration

| Field | Value |
|---|---|
| Run ID | `20261203T142656_140781Z` |
| Run Date | 2026-12-03 |
| Model | Qwen2.5-1.5B-Instruct |
| Model Tag | `qwen2.5:1.5b-instruct-fp16` |
| Precision | FP16 |
| Dataset | `openai/openai_humaneval` |
| Dataset Revision | config.json 참조 |
| Evaluation Split | test |
| Total Dataset | 164 |
| Evaluation Samples | 20 |
| Sampling Seed | 42 |
| Evaluation Method | Zero-shot Code Generation |
| Temperature | 0 |
| Generation Seed | 42 |
| Context Size | 4096 |
| Max Output Tokens | 512 |
| Generations per Question | 1 |
| Metric | Pass@1 |
| Scoring Protocol | Docker check v1 |
| Docker Image | `python:3.12-slim` |
| Image Digest | `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` |
| CPU Limit | 1 Core |
| Memory Limit | 256 MiB |
| Process Limit | 32 |
| Execution Timeout | 5 seconds |
| Network | Disabled |
| Run Command | `python InferenceEngine/ModelEvaluation/scripts/evaluate_humaneval.py` |
| Results Path | `results/humaneval/20261203T142656_140781Z_qwen2.5_1.5b-instruct-fp16/` |

#### Evaluator Verification

| Test | Expected | Actual |
|---|---|---|
| Canonical Solution | passed | passed |
| Incorrect Solution | failed | failed |
| Infinite Loop | timeout | timeout |

#### Evaluation Results

| Metric | Value |
|---|---:|
| Total Samples | 20 |
| Passed | 10 |
| Failed | 10 |
| Pass@1 | 50.00% |
| Timeout | 0 |
| Unparsed | 0 |
| API Errors | 0 |
| Runner Errors | 0 |
| Status | Completed |

#### Analysis

- 기준 정답, 오답, 무한 루프를 이용한 채점기 검산을 완료하였다.
- 20문항 모두 정상적으로 추론 및 채점되었다.
- 모델이 생성한 코드는 Docker 격리 환경에서 실행하였다.
- 코드 추출 실패 및 실행 환경 오류는 발생하지 않았다.
- 초기 검산에 사용한 3문항이 기준 평가에 포함되어 있다.
- 전체 164문항 중 20문항에 대한 표본 평가이므로 공식 전체 평가 점수와 구분한다.
- 이후 모델 비교에서 동일한 문항, 생성 설정, Docker 이미지 및 채점 정책을 유지한다.

### 6.3 Model Size Comparison

미실행.