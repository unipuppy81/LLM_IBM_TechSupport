# IBM TechSupport LLM — Local Deployment

Stage 7 배포 및 운영 가이드 (Windows / PowerShell 5.1+). 외부 공개는 범위에서 제외한다.

## 1. 시스템 구성

```text
Browser (/chat)
  -> FastAPI (/ask, /ask/stream)
  -> FIFO queue (기본 대기 8개, 제한 120초)
  -> 단일 ModelProcess / Agent Harness
  -> LLM controller + RAG (Dense/BM25, Reranker)
  -> NLI 근거 검증 -> 검증된 답변 및 출처 또는 거부
  -> JSONL 운영 로그, /health, /metrics
```

기존 Baseline(`AGENT_OPTIMIZE_READS=0`)을 유지한다. Docker는 Python/CUDA 및 애플리케이션 실행 환경을 패키징하며 모델 가중치, RAG 데이터 및 HF 캐시는 이미지 밖의 읽기 전용 마운트로 관리한다. 컨테이너 포트 8000은 호스트 IPv4 localhost에만 공개한다. 대화 UI의 표시 이력은 모델의 다중 턴 문맥 처리와 다르다.

## 2. 회사/집 PC 공통 준비

- Windows + WSL2 + Docker Desktop Linux backend + NVIDIA 드라이버. 회사 PC는 설치 및 데이터 취급 승인 필요.
- 저장소 및 `.venv` 준비. 검증된 회사 PC 환경: Python 3.12, torch 2.10.0+cu126, RTX 3080 Ti 12GB. 집 PC RTX 3060 Ti 호환성은 미검증.
- `IBMTechSupport/models`, `IBMTechSupport/data`와 검색 인덱스, Hugging Face Reranker/NLI 캐시를 사전에 준비한다. 기존 학습/검색 환경을 사용하며 이 가이드는 원본 데이터 취득이나 학습 재현 가이드는 아니다.
- 각 PC의 Python 환경 버전, 모델/인덱스 스냅샷을 별도로 일치시킨다. Git만으로 데이터 또는 실행 환경 전체가 동기화되지는 않는다.
- Docker Desktop 실행 후 저장소 루트에서 `.\.venv\Scripts\Activate.ps1`로 가상환경 활성화.

```powershell
cd .\IBMTechSupport\deployment\docker
```

필요한 경우에만 PC별 경로를 현재 PowerShell 세션에 지정한다.

```powershell
$env:AGENT_MODELS_DIR = 'D:\LLMAssets\models'
$env:AGENT_DATA_DIR = 'D:\LLMAssets\data'
$env:AGENT_HF_CACHE = 'D:\HF\hub'
# 기본 포트 8000과 충돌할 경우에만
$env:AGENT_HOST_PORT = '8001'
```

위 경로는 예시이며 실제 경로로 변경한다. 기본값은 프로젝트 상대 경로와 프로젝트 venv의 HF_HUB_CACHE이다. 이전 세션의 잘못된 환경변수는 `Remove-Item Env:AGENT_HF_CACHE` 등으로 제거한다. 캐시/모델 누락 시 preflight가 실패하며 임의로 다운로드하지 않는다.

다운로드한 ps1이 차단되면 출처와 내용을 확인하고 `Get-ExecutionPolicy -List`를 확인한다. 회사 정책이 허용하고 Process가 RemoteSigned인 경우 해당 스크립트만 `Unblock-File`한다. 시스템/그룹 정책을 우회하지 않는다.

## 3. 운영 명령

```powershell
.\start.ps1
.\status.ps1
.\logs.ps1 -Tail 20
.\restart.ps1
.\stop.ps1
```

`start.ps1`: 환경 준비 -> Compose 검증 -> 이미지 빌드 -> GPU/자산 preflight -> 컨테이너 시작 -> health 확인. `restart.ps1`은 먼저 정지하므로 서비스 중단이 발생한다. `stop.ps1`은 이미지/컨테이너/로그 볼륨을 보존한다. 실행 중이라면 다시 start하지 말고 status 또는 restart를 사용한다. 기본 접속: http://127.0.0.1:8000/chat (포트 변경 시 실제 출력 사용).

이미지: `ibm-techsupport-agent:stage7-monitoring`. 기존 `stage7` 이미지는 별도 태그. 단일 Compose 프로젝트 `docker`, 컨테이너 `docker-agent-1`, 볼륨 `docker_agent_logs`. 동일 Docker daemon에서 여러 checkout을 동시에 배포하지 않는다. `compose.local.yaml`의 `on-failure:3`은 비정상 종료에 대한 최대 3회 재시도이며 unhealthy 자체 또는 Windows 부팅 시 자동 실행을 뜻하지 않는다.

## 4. API 및 모니터링

| API | 역할 |
|---|---|
| GET `/chat` | 챗봇 UI |
| GET `/health` | Worker, FIFO 대기열, 복구 상태 |
| POST `/ask` | JSON 질문/응답 |
| POST `/ask/stream` | SSE 진행 이벤트 및 최종 응답 |
| GET `/metrics` | JSON 운영 지표 (Prometheus 포맷 아님) |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/metrics | ConvertTo-Json -Depth 10
Invoke-RestMethod -Uri http://127.0.0.1:8000/ask -Method Post -ContentType 'application/json' -Body '{"question":"Does StoredIQ support TLS 1.2?"}'
```

- 정상 종료율은 answered와 model_refused를 포함하며 정답률이 아니다. HTTP 200 역시 답변 정확도를 보장하지 않는다.
- SSE의 최종 이벤트 이전에 답변을 노출하지 않는지 확인한다. 정상 거부는 `INSUFFICIENT_INFORMATION`과 빈 출처로 반환한다.
- 요청별 JSONL은 `request_id`, 상태, 종료 사유, 시간 등을 저장한다. 질문/답변 원문 필드는 제외하도록 설계되어 있다. 기존 콘솔 로그까지 모든 민감 정보가 제거됐다고 보장하지 않는다.
- `/var/log/ibm-agent/agent.jsonl`은 Docker named volume에 보존된다. 로그는 5MiB × 현재 파일 및 백업 3개, GPU는 약 5초 주기. GPU 표본은 장치 전체이며 모델 단독/최대 VRAM이 아니다.
- `/metrics`는 실행 세션별 누적 카운터와 최근 1000개 지연 표본을 제공한다. P50/P95는 nearest-rank이며 서버 재시작 시 초기화된다. 운영 평균 RPS는 대기/시작 시간도 포함한다.
- `docker compose down -v`는 로그를 삭제할 수 있으므로 사용하지 않는다.

## 5. Stage 7-6 최종 검증 절차

테스트 중 UI/다른 클라이언트의 요청을 중단하고 동일 PC의 로컬 Docker 컨텍스트만 사용한다. 스크립트는 Python 표준 라이브러리와 기존 `local_deploy.py`를 사용한다. 결과의 표준 저장 위치는 `IBMTechSupport/evaluate_results/stage7_6_<UTC>.json`으로 통일한다. 최초 두 실측 보고서는 기존 코드 기본값인 `IBMTechSupport/results/`에 저장되었다. `check_final_deployment.py`의 기본 경로가 아직 `results`이면 아래처럼 `evaluate_results`로 수정한다. 이번 문서 갱신에는 Python 코드 변경이 포함되지 않는다.

```python
output = args.output or deploy.PROJECT / 'evaluate_results' / f'stage7_6_{stamp}.json'
```

기존 보고서는 보존한 상태에서 필요하면 표준 디렉터리로 이동한다. 보고서는 질문/답변 원문 대신 상태, 요청 ID, 시간과 검사 결과를 기록하도록 구성했다. 오류 상세 및 운영 메타데이터가 포함될 수 있으므로 공유 전에 확인한다.

### 5.1 단위/회귀 테스트

저장소 루트에서:

```powershell
$env:PYTHONPATH = (Resolve-Path .\IBMTechSupport\scripts).Path
python -m unittest agent.test_serve_agent agent.test_chat_ui agent.test_serving_optimization agent.test_monitoring -v
cd .\IBMTechSupport\deployment\docker
python -m unittest test_prepare_docker test_local_deploy test_final_deployment -v
```

예상 각각 41개 / 31개(기존 5 + 13 + 신규 13). Stage 7-3 Windows 경로 구분자 수정(`as_posix()`)을 유지한다. Worker 복구 실패를 의도적으로 발생시키는 테스트 로그와 최종 unittest 결과를 구분한다.

### 5.2 기본 실환경 검증

이미 healthy 상태면 재시작하지 않아도 된다. 정지 상태라면 `.\start.ps1`로 시작한 후:

```powershell
python .\check_final_deployment.py
```

검증: 로컬 포트/마운트/health, UI 정적 파일, 대표 질문 `/ask`, SSE 순서·검증 이벤트·최종 응답, 잘못된 요청 422, 범위 외 질문 진단, 동시 요청 4건, Metrics 차이 및 개별 JSONL 로그 일치. 동시 요청 결과는 대기 시간과 실행 시간의 관측값이며 엄밀한 FIFO 순서 또는 지속 처리량 벤치마크는 아니다. 기본 결과는 선택 테스트 3개가 SKIP이므로 `PASS_WITH_SKIPS`가 정상이다.

### 5.3 대기열 포화 및 장애 복구 (선택, 테스트 환경에서만)

기본 검사 성공 후 아래 명령 실행. **실제 서비스 중단을 일으키며, 사용 중인 서비스에는 실행하지 않는다.**

```powershell
python .\check_final_deployment.py --saturation --worker-recovery --container-recovery
```

- 대기열 포화: 기본 10개 동시 요청(대기 용량 8 + 2), HTTP 503/queue_full 및 미실행 확인. 부하 상황에 따라 포화가 관측되지 않으면 FAIL로 기록한다. 이는 인위적 테스트이며 운영 오류율과 분리한다.
- Worker 복구: idle 상태의 컨테이너 내부 Worker PID에 SIGKILL -> generation/PID/성공 카운터 변화 -> 대표 질문 재실행. 활성 추론 도중 장애나 timeout 복구와는 구분한다.
- 컨테이너 복구: idle 상태의 컨테이너 내부 Uvicorn 프로세스에 SIGKILL -> 같은 컨테이너 ID, RestartCount 증가, 새로운 run_id, healthy 및 대표 질문 재실행. Docker daemon 자체 재시작 또는 Windows 부팅 자동화 검증이 아니다.
- 실패 시 보고서의 FAIL 및 오류 상세를 확인하고 `.\status.ps1`, `.\logs.ps1 -Console`로 진단한다. 스크립트는 실패를 숨기거나 강제 복구하지 않으며 이후 검사를 중단한다. 필요 시 정상적으로 `.\restart.ps1` 실행한다.

### 5.4 브라우저 수동 검증

http://127.0.0.1:8000/chat 에서 다음을 각각 입력해 화면과 답변을 확인한다.

1. Does StoredIQ support TLS 1.2? — 기존 기준: v7.6.0.5 이상, Application Stack 및 Dataserver 지원. 실제 답변/출처를 검토한다.
2. Which StoredIQ components support TLS 1.2? — 출처 및 사실 확인.
3. What is the capital of France? — 기술지원 범위 외 질문. 이전 실제 실행은 answered로 기록되었으므로 범위 거부 정확도가 해결된 것으로 판단하지 않는다.

화면의 진행 이벤트/최종 답변/출처를 확인한다. 브라우저 검사와 자동 검사에서 사용하는 대표 질문은 전체 평가 데이터셋 정확도를 대체하지 않는다.

## 6. 현재 검증 결과 (2026-11-30)

| 단계 | 결과 |
|---|---|
| 7-1 Baseline | 실제 대표 질문 및 기본 serving 검증 완료 |
| 7-2 UI | 대표 브라우저 검증 완료 |
| 7-3 Docker | 이미지 빌드 531.1초, 11.6GB disk usage / 3.98GB content, GPU preflight 및 추론 완료 |
| 7-4 모니터링 | 단위/회귀 41/41, 실환경 요청 3건, 정상 종료 100%, 평균 실행 4.506초, P95 5.788초, JSONL 볼륨 유지 |
| 7-5 로컬 배포 | 13/13, 현재 PC의 start/stop/restart/status/logs 성공. 수동 재시작 초기화 18.897초 |
| 7-6 최종 검증 | 회사 PC 단위/회귀 72/72, 기본 통합 11 PASS + 3 SKIP, 전체 통합 14/14 PASS (장애 주입 포함) |

7-3~7-5 측정값은 별도의 실제 실행에서 얻은 결과이며 동일한 부하/환경 통제 하에 비교한 벤치마크가 아니다. 전체 기록은 `IBMTechSupport/docs/Depolyment.txt`, Stage 6은 `serving.txt` 참고. Stage 7은 회사 PC의 로컬 배포 및 정의된 통합 검증 범위에서 6/6 단계 완료(100%)로 판정한다. 집 PC 실행 및 전체 답변 품질은 별도 검증 대상이다.

### 6.1 최종 단위 및 회귀 테스트

| 테스트 그룹 | 통과 수 |
|---|---:|
| Serving | 23/23 |
| Chat UI | 5/5 |
| Serving Optimization | 7/7 |
| Monitoring | 6/6 |
| Docker Preparation | 5/5 |
| Local Deployment | 13/13 |
| Final Deployment | 13/13 |
| **합계** | **72/72** |

Serving/Chat UI/Optimization/Monitoring 41개: 1.525초. Docker Preparation/Local/Final 31개: 1.196초. 두 명령 모두 최종 `OK`. 의도적으로 Worker 복구 실패를 발생시키는 테스트의 traceback은 실패 판정이 아니다.

### 6.2 실환경 통합 결과

실행 환경: 회사 PC, RTX 3080 Ti 12GB, Windows/WSL2, Python 3.12, torch 2.10.0+cu126, CUDA 12.6, `stage7-monitoring`, localhost:8000, Baseline 유지. 결과 파일명(UTC):

- `stage7_6_20261130T084942360717Z.json`: PASS_WITH_SKIPS (11 PASS, 선택 검사 3 SKIP).
- `stage7_6_20261130T085031200774Z.json`: PASS (14 PASS, 0 FAIL/SKIP).

| 검증 항목 | 기본 | 전체 |
|---|---|---|
| 로컬 포트/마운트/초기 Health | PASS | PASS |
| 초기 Metrics | PASS | PASS |
| UI 리소스 3개 | PASS | PASS |
| 대표 질문 /ask | PASS | PASS |
| SSE 이벤트 및 검증 순서 | PASS | PASS |
| 잘못된 입력 HTTP 422 | PASS | PASS |
| 범위 외 질문 진단 (거부 정확도 아님) | PASS | PASS |
| 동시 요청 4건 | PASS | PASS |
| 대기열 포화 | SKIP | PASS |
| Metrics 증가량 | PASS | PASS |
| 요청별 JSONL 및 원문 필드 검사 | PASS | PASS |
| idle Worker 복구 | SKIP | PASS |
| 컨테이너 자동 재시작 | SKIP | PASS |
| 최종 Health | PASS | PASS |

### 6.3 성능 관측값

| 지표 | 기본 검사 | 전체 검사 |
|---|---:|---:|
| 단일 /ask 전체 처리 시간 | 5.770초 | 4.636초 |
| SSE 최초 이벤트 | 47ms | 62ms |
| SSE 클라이언트 완료 시간 | 4.516초 | 4.593초 |
| SSE 이벤트 수 | 20 | 20 |
| 동시 요청 4건 완료 | 20.594초 | 19.141초 |
| 동시 요청 처리량 | 0.194 req/s | 0.209 req/s |
| Metrics 요청 증가량 | 8 | 18 |
| HTTP 상태 증가량 | 200: 7, 422: 1 | 200: 16, 503: 1, 422: 1 |
| 검증된 요청 로그 수 | 7 | 17 |
| 로그 오류 | 0 | 0 |

두 실행 모두 SSE `verified_before_answer=true`, 대표 질문 출처 1개, 동시 요청 4건 HTTP 200. 전체 검사의 Metrics/로그 대조는 장애 복구 검사 전의 값이다. HTTP 422는 입력 검증으로 발생했고, 503은 의도적인 대기열 포화에 따른 거부다. GPU 순간 표본은 전체 검사에서 6,018/12,288 MiB, 사용률 46% (장치 전체, 최대값 아님). 단일 실행/짧은 배치 관측으로 지속 처리량이나 오버헤드를 확정하지 않는다.

전체 검사 동시 요청 4건(대기 시간 오름차순, 초):

| 대기 | 실행 | 전체 |
|---:|---:|---:|
| 0.000254 | 4.525444 | 4.525701 |
| 4.525669 | 4.552505 | 9.078177 |
| 9.065265 | 4.609243 | 13.674511 |
| 13.674527 | 5.236267 | 18.910798 |

### 6.4 대기열 포화 및 장애 복구

- 10건 동시 요청: 9건 HTTP 200, 1건 HTTP 503 (`queue_full`, 실행 시간 0초). 배치 44.250초, 정상 수락 처리량 0.203 req/s, 최대 요청 처리 시간 43.712초. 대기 용량 8개 + 실행 1개 구성에 부합한다.
- idle Worker SIGKILL: PID 10 → 1016, generation 2, restart_successes 1. 복구 시간 18.897초, polling 포함 20.985초. 복구 후 /ask HTTP 200, 5.393초, 출처 1개.
- 컨테이너 내 Uvicorn SIGKILL: RestartCount 0 → 1, polling 포함 복구 22.609초. 복구 후 /ask HTTP 200, 5.684초, 출처 1개. 최종 health ready, worker_alive=true, busy=false, queue_depth=0, 초기화 19.424초. Worker 카운터는 새 서버 세션에서 초기화된다.
- 두 검사 모두 `outside_domain_review_required=true`; 범위 외 질문도 `answered` 및 출처 1개로 반환됐다. 진단 실행 자체는 PASS이나 거부 정책 또는 답변 타당성은 확인되지 않았다.

## 7. Git 및 운영 제한

Git에는 소스, 배포 스크립트, Compose/Dockerfile, 문서 및 검토한 의존성 명세만 관리한다. 회사 데이터, 모델 가중치, HF 캐시, 로그, `build_context`, `.env.build`, 비공개 검증 결과(`evaluate_results` 및 기존 `results`)는 제외 여부를 확인한다. Docker 이미지는 각 PC에서 빌드하며 태그는 변경 가능하다. 버전 재현에는 base image digest, transitive dependency lock, 모델/데이터 버전 일치도 필요하다. 생성된 `requirements.lock.txt`는 PC별 환경에서 재생성되므로 변경 내용을 확인한다.

미검증/제한: 집 PC 실제 실행, Docker daemon 재시작 및 Windows 부팅 자동 실행, 반복 장애 시 3회 한도 도달, 장시간 안정성, 모니터링 오버헤드, 전체 평가셋의 정답률·근거 품질·범위 거부율, Docker active-request timeout/queue timeout의 실환경 장애 시험. 현재 인증·HTTPS·원격 모니터링·인터넷 공개는 구성하지 않는다. 외부 접근이 필요한 경우 별도 보안 설계 및 승인 필요. `--time` deprecated 경고는 기존 7-5 코드에 남아 있다.
