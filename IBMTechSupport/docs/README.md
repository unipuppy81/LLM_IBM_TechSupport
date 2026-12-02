# IBM TechSupport — 개발·실험·운영 문서

정리 기준: 2026-12-01. Qwen2.5-1.5B-Instruct 기반 로컬 IBM 기술지원 QA 프로젝트. 이 문서는 개발 이력과 현재 배포 상태를 구분한다. 연구용 데이터·모델·평가 결과는 별도 관리한다.

## 현재 시스템

| 항목 | 현재 상태 |
|---|---|
| 기본 서비스 | QLoRA RAG (API v2) |
| 비교 서비스 | Tool Calling Agent (API v1) |
| 추론 | 단일 GPU Worker, 모델 지연 로딩, Agent/RAG 전환, FIFO |
| 근거 | Constraint-aware Hybrid Retrieval (Stage3) → Top3 원본 청크(최대 12,000자) → 생성 → NLI + Applicability |
| 평가 | 신규 120문항, v3.13 자동 승인과 외부 LLM 기술 평가 구분 |
| UI | Chat workspace, 로컬 대화 저장, Agent/RAG 선택, 실제 SSE 실행 이벤트, Markdown-it |
| 배포 | Windows / Docker Desktop WSL2 / CUDA, localhost:8000 |

V2는 신규 평가에서 외부 LLM 기준 기술 정답 45/80(56.25%), 오거부 2/80(2.5%), 불가능 응답 18/40(45%), Youden's J 52.5%p로 선정했다. 이는 사람 검증 정확도나 V1 대비 우위의 증거가 아니다. V1은 별도의 도구 호출 구현이다. 자세한 지표·선정 근거는 [05_evaluation.md](05_evaluation.md)만을 최종 비교 기준으로 사용한다.

## 문서 안내

| 문서 | 담당 범위 |
|---|---|
| [01_retrieval.md](01_retrieval.md) | 데이터 준비, 검색 최적화, Stage2/3 |
| [02_rag.md](02_rag.md) | 생성·근거 판별, Strict→A/B→C1, 런타임 검증 |
| [03_judge.md](03_judge.md) | 오프라인 기술 평가 Judge의 개발 및 한계 |
| [04_finetuning.md](04_finetuning.md) | SFT/LoRA/QLoRA, 실패 분석, DPO/DAPT, 학습 진입점 |
| [05_evaluation.md](05_evaluation.md) | 개발 실험과 신규 최종 6개 구성 비교, 데이터·지표 |
| [06_agent_harness.md](06_agent_harness.md) | 정책 기반 V1~V4와 최종 도구 호출 Agent |
| [07_serving_deployment.md](07_serving_deployment.md) | API, SSE, Worker, 운영, Docker, 리팩토링 검증 |
| [08_ui_ux.md](08_ui_ux.md) | UI 설계, Hallmark/Impeccable, Markdown-it, 검증 |
| [refactor_archive.md](refactor_archive.md) | 삭제된 실험 소스의 Git 복구 경로 및 SHA 기록 |
| `install_ui_dependencies.ps1`, `third_party/markdown-it.LICENSE.txt` | UI 의존성 설치 및 라이선스 |

## 재현 및 변경 원칙

- 현재 진입점은 04/05/07/08 문서에서만 관리한다. 과거 스크립트 명령은 원본 이력 또는 `refactor_archive.md`의 Git 버전에서 복구한 뒤 사용한다. 삭제된 파일을 현 작업 트리에서 실행할 수 있다고 가정하지 않는다.
- 원본 `docs (2).zip`의 26개 파일은 별도 원본 아카이브에 보존했다. 통합 문서는 주요 설계·수치·판단을 선별한 기술 문서이며 모든 원본 로그의 전사본은 아니다. 135문항 상세 사례 분석은 원본 아카이브에 남긴다.
- 문서 작성 시 최신 사용자 실행 로그를 추가 반영했다. 기존 실험의 설정 및 결과는 원본 문서에 근거하며, 이번 문서 작업에서 GPU 실험을 다시 실행하거나 결과 JSON 전체를 재채점하지 않았다.
- 수치 충돌은 상세 평가 기록을 우선한다. 예: A의 기술 정답률은 요약의 62.23%가 아니라 51/77 = 66.23%. `test_clean`은 구조·임계값 선정에 사용되었으므로 독립 평가로 표현하지 않는다.
- 실험·운영 성능은 데이터, Judge, 하드웨어, 실행 범위가 같은 경우에만 직접 비교한다. 원본 자료와 신규 보완 기록의 출처는 각 문서 끝에 표시했다.

## 명명 규칙

[현재 기능 명칭과 기존 버전 대응표](naming.md)를 참고한다.
