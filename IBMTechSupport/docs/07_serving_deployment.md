# 07. Serving · Docker 배포 · 소스 리팩토링

## 현재 아키텍처

브라우저 → FastAPI/Uvicorn(HTTP/SSE) → FIFO 요청 대기열 → Router → 단일 GPU Worker(V1 또는 V2) → 검색·생성·검증 → 최종 응답. 요청별 상태를 격리하고 동일 버전 Worker를 재사용한다. 다른 버전 요청 시 기존 Worker 종료 후 새 모델을 로딩한다. V2 기본 선택, lazy loading, 요청 동시 실행 1개, 대기열 8개, 대기 제한 120초. 한 번에 V1과 V2를 GPU에 모두 올리지 않는다. 별도 fallback으로 결과를 바꾸지 않는다.

| 인터페이스 | 기능 |
|---|---|
| `/chat` | 모델 선택형 채팅 화면 |
| `/models` | 지원 버전과 기본 모델 |
| `/ask` | 동기 JSON 질문/응답 |
| `/ask/stream` | SSE 실행 진행 및 검증된 최종 응답 |
| `/health` | Router, Worker, 활성 버전, queue 상태 |
| `/metrics` | 요청/상태/지연/GPU/Worker/로그 집계 |

입력은 현재 질문과 버전. 빈 질문·잘못된 버전은 422. 대기열 초과 503, 대기 시간 초과 504 등 오류는 성공 답변과 분리한다. 진행 이벤트와 최종 검증 상태를 분리하며 토큰 단위 미검증 답변 스트리밍을 하지 않는다. 클라이언트는 request_id/seq/version 및 terminal 이벤트를 검증한다. 실패 복구, timeout, 기록 보존을 구현했으나 최신 V2 통합 배포의 장애 시나리오 전수 재시험은 수행하지 않았다.

### 주요 현재 파일

- `scripts/agent/multi_model_chat.py`, `multi_model_api.py`, `model_router.py`: UI 제공, HTTP API, Worker 전환.
- `scripts/agent/agent_tool_calling.py`, `qlora_rag_runtime.py`, `scripts/inference_core.py`: V1/V2 및 공통 추론.
- `scripts/agent/check_multi_model_serving.py`: 버전 전환 및 프로토콜 통합 검사.
- `deployment/docker/build_multi_model.py`, `prepare_docker.py`, `preflight.py`, `preflight_multi_model.py`, `Dockerfile.multi-model`: 이미지 빌드, 자산·CUDA·NF4·Adapter·컴파일러 사전 검증.

## 기존 Stage6/7 성능 및 실패 분석(11월 30일, V1)

정책 비교는 5개 고유 질문을 동시성 1/2/4 조건에서 반복 측정한 각 36개 요청이며 일반화 정확도 실험이 아니다.

| 측정값 | Baseline | 반복 조회 제한 Optimized |
|---|---:|---:|
| 정상 종료 | 27/36 | 21/36 |
| answered | 12 | 6 |
| model_refused | 15 | 15 |
| step_limit | 0 | 6 |
| queue_timeout | 0 | 1 |
| 실제 도구 실행 | 72 | 51 |
| 반복 요청률 | 55.56% | 66.00% |
| 검증 호출/거절 | 18/6 | 42/36 |
| 관측 최대 GPU MiB | 8715 | 12018 |
| 측정 구간 합계(s) | 591.250 | 1042.812 |

최적화는 기존 승인 6개 측정 요청을 step_limit으로 변경했고 새 승인 없음. 실제 도구 성공률은 모두 100%. 품질 채점 미실행. 원인을 완전히 분리하지 못했으므로 `AGENT_OPTIMIZE_READS=0` 유지.

기존 Stage7 모니터링 이미지(`stage7-monitoring`)는 RTX 3080 Ti 12GB/torch 2.10.0+cu126 회사 PC에서 72/72 단위 테스트, 동시 4건 HTTP 200, 대기열 포화 10건 중 9 성공/1 queue_full, idle Worker 복구 18.897초(폴링 포함 20.985초), 컨테이너 복구(폴링 포함) 22.609초 검증. 전체 검사 18건 중 16×200, 1×503, 1×422; 17개 요청 로그 일치, 로그 오류 0. 대표 SSE 완료 4.593초, 최초 이벤트 .062초, 검증 이후 답변 확인. 범위 외 질문 answered는 별도 검토 필요. 이 결과는 이전 V1 이미지와 특정 PC 조건이며 현재 V2 이미지의 부하·장애 복구 성능으로 일반화하지 않는다.

## 10단계 소스 리팩토링(12월 1일)

원래 프로젝트 Python 181개, 통합 진입점/공통 파일 3개 추가 후 184개, 과거 실험 82개 삭제 후 102개. 원래 대비 79개(43.6%) 순감소. 현재 서비스 정적 import closure 55→32→24개; 정리 후 24개 유지. 분석 도구는 정확 AST 중복 그룹 61, 유사 그룹 113을 보고했으나 유사도가 의미적 동일성을 보장하지 않는다. 현재 실행 경로를 분리하고 실험 파일을 Git 이력으로 보존했다.

| 단계 | 결과 |
|---|---|
| 10-1~3 | 의존성 조사, runtime 실험 코드 의존 제거, 공통 모듈 추출 |
| 10-4~5 | 평가/학습 진입점 통합 및 기존 자산 무결성 검증 |
| 10-6 | 과거 실험 파일 82개 정리; `ibm-pre-refactor-9696ed3` 복구 Tag |
| 10-7 | Agent 70 + 평가 9 + Docker 31 + C1 8 + Router 9 + Serving 8 + UI 17 = 152/152 통과 |
| 10-8 | 실제 RTX 3060 Ti 추론 및 Docker 재빌드 통과 |

10-7 실제 로컬 모델 전환 V1→default V2→V1 31.05/23.72/25.64초, 10-8 Docker 전환 39.88/51.69/41.91초. Docker 상태 Healthy, 정상 요청 3/3, 잘못된 요청 4/4 차단, 서버/Worker/로그 오류 0. 최종 통합 학습/평가의 실제 GPU 재실행은 하지 않았다. 과거 실험 및 복구 경로는 [refactor_archive.md](refactor_archive.md)를 참조한다.

## 11단계 UI 반영 최신 이미지(12월 1일)

| 항목 | 확인 결과 |
|---|---|
| 환경 | RTX 3060 Ti 8GB, Python 3.12, torch 2.14.1+cu126, CUDA 12.6 |
| bitsandbytes / peft / accelerate | 0.50.2 / 0.21.2 / 1.15.0 (실행 로그) |
| 컴파일러·C/Python headers | PASS |
| CUDA·캐시·Adapter SHA·NF4 probe | PASS |
| 이미지 | `ibm-techsupport-agent:v2` |
| 빌드 manifest list digest | `sha256:aa40b1a8d206d2892720e6d1c1c27db8f4a51576f1061c6c0e2dab2867a48bb2` |
| V1 보존 digest | `sha256:12d2ab5690568fa23c716c3ed933c1a34760a60d46c8aaacf1d32c5d02c2ce59` |
| 컨테이너 | `docker-v2-agent-1`, Healthy |
| UI SSE | 10/10 PASS |
| Markdown-it | 컨테이너 내 100,786 bytes 확인 |
| 실서비스 전환 | V1 46.08초 → default V2 59.98초 → V1 51.28초, PASS |

모델 전환 시간에는 로딩 및 실제 질문 처리 비용이 포함될 수 있으므로 평균 응답 지연 또는 처리량으로 사용하지 않는다. 11단계에서는 전체 152건을 재실행했다고 주장하지 않는다. 이전 10단계 결과와 최신 UI 10건·프로토콜 통합 결과를 구분한다.

## 실행 및 배포 (Windows PowerShell, 저장소 루트, .venv)

로컬 UI 개발 시 기존 Docker 컨테이너의 포트 및 GPU 사용을 먼저 해제한다. V1/V2 통합 컨테이너만으로 두 모델 사용 가능.

```powershell
docker ps --filter "publish=8000"
docker stop docker-agent-1 docker-v2-agent-1
Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
python -m uvicorn agent.multi_model_chat:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000 --workers 1
```

존재하지 않는 컨테이너는 중지 대상에서 제외한다. 포트가 계속 점유되면 소유 프로세스를 확인한다. Docker Desktop backend를 강제 종료하지 않는다. UI 확인 후 로컬 서버를 Ctrl+C로 종료한다. Docker 재빌드는 다른 GPU 서비스 및 동일 포트 서비스를 중지한 상태에서 실행:

```powershell
python IBMTechSupport/deployment/docker/build_multi_model.py
# Build 및 Preflight 성공 이후에만 다음 실행
python -c "import sys; sys.path.insert(0,'IBMTechSupport/deployment/docker'); from build_multi_model import compose,local_environment; compose('up','-d','--no-build','--wait','agent',env=local_environment())"
python IBMTechSupport/scripts/agent/check_multi_model_serving.py
docker ps
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics | ConvertTo-Json -Depth 10
```

접속 `http://127.0.0.1:8000/chat`. 포트 8000 충돌의 실제 원인은 이전 `docker-agent-1`이 같은 포트를 발행한 것(WinError 10048 / port already allocated). 두 서비스 중지 후 해결. 빌드 실패 시 기존 이미지로 up을 진행하지 않는다. 로그/자산/이미지 삭제는 불필요. 캐시 자산과 모델/데이터는 기존 로컬 경로·mount로 관리하며 소스 이미지에 전체 자산을 포함하지 않는다.

### 운영 한계

로컬 전용, 인증·HTTPS·원격 서비스 미구현. 장시간 부하, V2 장애 복구 전수, 실제 재학습·재평가, 연결 해제 후 GPU 작업 취소는 미검증. 질문·문서·로그에 민감 데이터가 있을 수 있으므로 Git에 모델·회사 데이터·캐시·비공개 평가 결과를 올리지 않는다. 원본 Stage7의 로그 원문 필드 검사 통과는 해당 로그 샘플에 한정된다.

원본: `serving.txt`, `Depolyment.txt`, `refactor_archive.md`, `과정.txt`. 보완: 10-6~10-8 및 11단계 실제 사용자 로그. 이전 GPU/이미지와 최신 환경을 분리해 기술했다.
