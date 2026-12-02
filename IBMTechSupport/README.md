# IBM TechSupport LLM

IBM 기술 문서에 근거해 지원 질문에 답하고, 근거가 부족하면 거부하도록 구성한 로컬 LLM 서비스다. 문서 검색, 생성, 근거 검증을 분리했고 학습과 Agent 경로를 실험했다. 현재 기본 제공 경로는 **V2: Stage3 검색 + C1 근거 보존 + Context QLoRA 생성 + Grounding Verifier**다. 서비스의 **V1**은 LLM이 검색·문서 읽기·답변/거부를 선택하는 Tool Calling 경로다.

## 구성과 실행 환경

| 층 | 현재 구성 |
|---|---|
| 문서 검색 | BM25 + Dense, RRF, FAISS HNSW, CrossEncoder 재정렬 |
| V2 추론 | Stage3 Top10 검색 → 상위 원본 청크 Top3 보존 → Qwen2.5-1.5B-Instruct + Context QLoRA 생성 → NLI/Applicability 승인·거부 |
| V1 추론 | 질문별 Harness가 허용 행동·한도를 관리하고 Qwen Controller가 다음 행동을 선택; 검색·읽기 결과를 다시 입력 |
| 서비스 | FastAPI, Uvicorn, HTTP/SSE, FIFO 대기열, V1/V2 Router, 단일 GPU Worker |
| 배포 | 로컬 Docker 이미지와 브라우저 UI; 기본 V2, 모델 전환 시 Worker 교체 |
| 검증된 최신 로컬 환경 | RTX 3060 Ti 8GB, Python 3.12, CUDA 12.6, torch 2.14.1+cu126(2026-12-01 실행 기록) |

## 대표 결과

신규 `test_fresh_120.json` 120문항(답변 가능 80, 불가능 40)에 6개 구성을 고정해 비교했다. 기술 정답은 **외부 LLM(ChatGPT)의 동일 IBM 참조 근거 기반 재평가**이며 사람·전문가 채점이 아니다. 오거부는 가능 문항 중 거부 마커 출력 비율, 불가능 응답은 불가능 문항 중 거부 마커가 아닌 출력 비율이다. 오프라인 v3.13 AutoPass와 기술 정답률은 다르다.

| 구성 | 기술 정답/80 | 오거부/80 | 불가능 응답/40 | Token F1 | J |
|---|---:|---:|---:|---:|---:|
| Base | 5 (6.25%) | 0 (0%) | 40 (100%) | 30.03% | 0 |
| Base + RAG C1 | 42 (52.50%) | 2 (2.50%) | 25 (62.50%) | 52.18% | 35.00 |
| RAG C1 + LoRA | 51 (63.75%) | 3 (3.75%) | 34 (85.00%) | 59.65% | 11.25 |
| **RAG C1 + QLoRA (현재 V2)** | **45 (56.25%)** | **2 (2.50%)** | **18 (45.00%)** | **48.04%** | **52.50** |

최종 V2는 정답률 최고 구성은 아니지만 불가능 응답 18/40과 J 52.50으로 6개 구성 중 거부 판별력이 가장 높아 선택했다. Base 대비 정답 +50%p, 불가능 응답 −55%p였고 오거부는 0→2.50%로 증가했다. 이 비교에 **현재 서비스 V1 Agent는 포함되지 않는다.** 기존 `test_clean`은 C1 구조·임계값을 선택하는 데 사용했으므로 독립 최종 결과로 제시하지 않는다.

## 문서 안내

1. [데이터 정리 · 평가 · Judge](docs/readme/01_data_evaluation.md): 정제, 세트 분리, 지표, 기술 채점, 6종 비교.
2. [검색 최적화 · RAG](docs/readme/02_retrieval_rag.md): BM25/Dense/FAISS/Stage3, 근거 보존 C1, 검증 정책.
3. [Fine-tuning](docs/readme/03_finetuning.md): LoRA/QLoRA 실패 분석, 학습 데이터·손실·DPO/DAPT, 최종 Adapter.
4. [Agent · Harness](docs/readme/04_agent_harness.md): 과거 정책형 V1~V4와 현재 Tool Calling V1, 실행 제한·검증.
5. [Serving · Deployment](docs/readme/05_serving_deployment.md): FastAPI/Uvicorn, 요청 처리, Docker/UI, 실행 명령과 운영 한계.

## 해석 범위

Judge v3.13의 개발 자료 판정 일치율은 신규 데이터의 독립 정확도를 뜻하지 않는다. 외부 LLM 재평가도 전문가 블라인드 검증은 아니다. 신규 120문항은 배포 모델을 선택하는 데 사용했으므로, 선택된 V2의 별도 독립 일반화 성능은 아직 측정되지 않았다. 현재 배포는 로컬 전용이며 인증·HTTPS·원격 운영과 장시간 V2 부하·장애 복구는 검증되지 않았다.
