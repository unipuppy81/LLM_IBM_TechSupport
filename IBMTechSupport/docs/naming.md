# 명명 규칙 및 현재 실행 구조

현재 실행 경로에는 기능 중심 명칭을 사용한다. 과거 실험의 Stage/Version 및 결과 경로는 재현성을 위해 변경하지 않는다.

| 구분 | 현재 표시/명칭 | 기존 명칭 또는 호환 식별자 |
|---|---|---|
| 서비스 1 | Tool Calling Agent | API `v1` |
| 서비스 2 (기본) | QLoRA RAG | API `v2`, C1 + Context QLoRA |
| 검색 | Constraint-aware Hybrid Retrieval | Stage2/Stage3, 검색 옵션 `stage2`/`stage3` |
| 컨텍스트 | Top3 원본 청크 보존 | C1 |
| 런타임 검증 | NLI + Applicability Verifier | Grounding Verifier V4 계열 |
| 오프라인 평가 | Technical Evaluation Judge | 동결 Judge v3.13 |

## 현재 실행 진입점

저장소 루트에서 실행한다.

```powershell
python -m uvicorn agent.multi_model_chat:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000 --workers 1
python IBMTechSupport/scripts/agent/check_multi_model_serving.py
python IBMTechSupport/deployment/docker/build_multi_model.py
python IBMTechSupport/scripts/evaluate/evaluate_models.py
python IBMTechSupport/scripts/finetuning/train_models.py
python -m pytest -q
node --test IBMTechSupport/scripts/agent/test_chat_workspace.cjs
```

서버 통합 검사와 Docker 빌드는 별도 명령이며 같은 포트/GPU를 점유하는 기존 서버를 먼저 정리한다. 상세 절차는 [07_serving_deployment.md](07_serving_deployment.md) 참조.

## 코드 구조

- `scripts/constraint_retrieval.py`: 기술 식별자 제약을 적용한 검색(Stage2 및 Stage3 경로).
- `scripts/inference_core.py`: 공통 검색, 생성, 검증.
- `scripts/agent/agent_tool_calling.py`: Tool Calling Agent.
- `scripts/agent/qlora_rag_runtime.py`: QLoRA RAG.
- `scripts/agent/model_router.py`: 단일 Worker 및 모델 선택.
- `scripts/agent/multi_model_api.py`, `multi_model_chat.py`: API 및 UI 진입점.
- `scripts/agent/chat_ui/chat_workspace.*`: 통합 UI.
- `scripts/evaluate/judge_quality/`: 오프라인 기술 평가 Judge.
- `scripts/evaluate/`, `scripts/finetuning/`: 현재 통합 진입점과 과거 실험 코드가 함께 보존된다. `run_stage*` 등은 역사적 실험 명칭이다.
- `configs/`, `evaluate_results/`, 모델 경로: 기존 실험 식별자 유지.
- `deployment/docker/`: 기존 단일 Agent 배포 및 통합 `*.multi-model*` 배포. 이미지 태그 `:v1`, `:v2`, Compose 프로젝트 `docker-v2`는 그대로 유지한다.

기존 API 요청/응답의 `version`, `v1`/`v2`, SSE 이벤트 및 브라우저 저장 키는 변경하지 않는다. 모델 성능, 임계값, 실험 수치도 변경하지 않는다. 기존 파일명 명령은 위 새 진입점으로 전환한다. 과거 복구 절차는 [refactor_archive.md](refactor_archive.md)를 참조한다.

## 파일명 대응표

| 이전 | 현재 |
|---|---|
| `IBMTechSupport/scripts/stage2_retrieval.py` | `IBMTechSupport/scripts/constraint_retrieval.py` |
| `IBMTechSupport/scripts/agent/c1_qlora_runtime.py` | `IBMTechSupport/scripts/agent/qlora_rag_runtime.py` |
| `IBMTechSupport/scripts/agent/serve_agent_versions.py` | `IBMTechSupport/scripts/agent/multi_model_api.py` |
| `IBMTechSupport/scripts/agent/serve_chat_versions.py` | `IBMTechSupport/scripts/agent/multi_model_chat.py` |
| `IBMTechSupport/scripts/agent/check_versioned_serving.py` | `IBMTechSupport/scripts/agent/check_multi_model_serving.py` |
| `IBMTechSupport/scripts/agent/chat_ui/versions.html` | `IBMTechSupport/scripts/agent/chat_ui/chat_workspace.html` |
| `IBMTechSupport/scripts/agent/chat_ui/versions.css` | `IBMTechSupport/scripts/agent/chat_ui/chat_workspace.css` |
| `IBMTechSupport/scripts/agent/chat_ui/versions.js` | `IBMTechSupport/scripts/agent/chat_ui/chat_workspace.js` |
| `IBMTechSupport/scripts/agent/test_chat_versions.cjs` | `IBMTechSupport/scripts/agent/test_chat_workspace.cjs` |
| `IBMTechSupport/deployment/docker/build_versions.py` | `IBMTechSupport/deployment/docker/build_multi_model.py` |
| `IBMTechSupport/deployment/docker/preflight_versions.py` | `IBMTechSupport/deployment/docker/preflight_multi_model.py` |
| `IBMTechSupport/deployment/docker/compose.versions.yaml` | `IBMTechSupport/deployment/docker/compose.multi-model.yaml` |
| `IBMTechSupport/deployment/docker/Dockerfile.versions` | `IBMTechSupport/deployment/docker/Dockerfile.multi-model` |
| `IBMTechSupport/deployment/docker/Dockerfile.versions.dockerignore` | `IBMTechSupport/deployment/docker/Dockerfile.multi-model.dockerignore` |
| `IBMTechSupport/tests/retrieval/test_stage2_retrieval.py` | `IBMTechSupport/tests/retrieval/test_constraint_retrieval.py` |
