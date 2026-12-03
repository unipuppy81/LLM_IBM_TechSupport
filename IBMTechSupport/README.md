# IBM TechSupport LLM

IBM 기술 문서를 기반으로 기술지원 질문에 답변하고, 근거가 부족한 경우 응답을 거부하도록 설계한 로컬 LLM 서비스다.

Hybrid Retrieval, RAG, Parameter-Efficient Fine-tuning, Grounding Verification, Tool Calling Agent를 구현했으며, GPU 추론 서버와 Docker 기반 배포 환경을 구축했다.

## 현재 시스템

| 항목 | 현재 구성 |
|---|---|
| 기본 서비스 | RAG + Context QLoRA (API V2) |
| 비교 서비스 | Tool Calling Agent (API V1) |
| 검색 | BM25, Dense Retrieval, RRF, FAISS HNSW, CrossEncoder |
| 생성 모델 | Qwen2.5-1.5B-Instruct + Context QLoRA |
| 검색 및 근거 검증 | Constraint-aware Hybrid Retrieval → 원본 청크 보존 → 근거 기반 생성 → NLI + Applicability 검증 |
| 추론 | 단일 GPU Worker, 모델 지연 로딩, FIFO 요청 큐 |
| 평가 | 기술 평가 Judge, 신규 데이터셋 기반 모델 비교 |
| API 서버 | FastAPI, Uvicorn, HTTP/SSE |
| UI | Chat Workspace, 로컬 대화 저장, Agent/RAG 선택, SSE 실행 이벤트, Markdown-it |
| 배포 | Windows / WSL2 / Docker Desktop / CUDA |

## 대표 평가 결과

평가 데이터: `test_fresh_120.json` (답변 가능 80문항, 답변 불가능 40문항)

| 모델 구성 | 기술 정답률 | 오거부율 | 불가능 응답률 | Token F1 | Youden's J |
|---|---:|---:|---:|---:|---:|
| Base | 6.25% | 0.00% | 100.00% | 30.03% | 0.00 |
| Base + LoRA | 7.50% | 0.00% | 100.00% | 21.30% | 0.00 |
| Base + QLoRA | 8.75% | 0.00% | 100.00% | 21.83% | 0.00 |
| RAG | 52.50% | 2.50% | 62.50% | 52.18% | 35.00 |
| RAG + Context LoRA | 63.75% | 3.75% | 85.00% | 59.65% | 11.25 |
| **RAG + Context QLoRA** | **56.25%** | **2.50%** | **45.00%** | **48.04%** | **52.50** |

기술 정답률은 IBM 참조 근거를 기반으로 외부 LLM(ChatGPT)을 활용해 평가했으며, 나머지 지표는 기존 평가 코드로 산출했다.

기술 정답률, 응답 거부 성능 및 GPU 메모리 효율을 종합적으로 고려하여 **RAG + Context QLoRA**를 서비스 V2의 최종 구성으로 선정했다.

### Base 모델 대비 성능 변화

| 평가 지표 | Base | RAG + Context QLoRA | 변화 |
|---|---:|---:|---:|
| 기술 정답률 | 6.25% | 56.25% | +50.00%p |
| 오거부율 | 0.00% | 2.50% | +2.50%p |
| 불가능 응답률 | 100.00% | 45.00% | −55.00%p |
| Token F1 | 30.03% | 48.04% | +18.01%p |

상세 평가 방법 및 모델 선정 근거는 [Data Engineering & Evaluation](docs/01_data_evaluation.md)에서 확인할 수 있다.

## 실행 환경

| 항목 | 구성 |
|---|---|
| OS | Windows / WSL2 |
| GPU | NVIDIA GeForce RTX 3060 Ti 8GB |
| Python | 3.12 |
| CUDA | 12.6 |
| PyTorch | 2.14.1+cu126 |
| 컨테이너 | Docker Desktop |
| 서비스 주소 | http://localhost:8000/chat |

설치, 실행 및 운영 방법은 [Deployment Guide](deployment/README.md)를 참고한다.

## 문서 안내

| 문서 | 주요 내용 |
|---|---|
| [01. Data Engineering & Evaluation](docs/01_data_evaluation.md) | 데이터 전처리, 평가 데이터셋 구축, 기술 평가 Judge 및 최종 모델 선정 |
| [02. Retrieval & RAG](docs/02_retrieval_rag.md) | Hybrid Retrieval, 검색 최적화, RAG 및 근거 검증 |
| [03. Fine-tuning & Parameter-Efficient Learning](docs/03_finetuning.md) | SFT, LoRA, QLoRA, DPO, DAPT 학습 실험 및 GPU 메모리 비교 |
| [04. Agent & Harness](docs/04_agent_harness.md) | Agent 아키텍처, Tool Calling, 상태 관리 및 Harness 실행 제어 |
| [05. Serving & Deployment](docs/05_serving_deployment.md) | API 서버, GPU 자원 관리, 요청 스케줄링, SSE 및 Docker 배포 |
