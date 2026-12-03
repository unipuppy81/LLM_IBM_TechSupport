# IBM TechSupport — Local Deployment

IBM 기술지원 LLM 서비스를 Docker 기반 로컬 환경에서 실행하고 관리하기 위한 배포 가이드다.

## 실행 환경

| 항목 | 구성 |
|---|---|
| OS | Windows / WSL2 |
| 컨테이너 | Docker Desktop (Linux Backend) |
| GPU | NVIDIA CUDA 지원 GPU |
| Python | 3.12 |
| API 서버 | FastAPI / Uvicorn |
| 기본 서비스 | RAG + Context QLoRA (V2) |
| 비교 서비스 | Tool Calling Agent (V1) |
| 기본 포트 | 8000 |

## 사전 준비

- NVIDIA GPU 드라이버 설치
- WSL2 및 Docker Desktop 설치
- 프로젝트 Python 가상환경 구성
- 모델 가중치 및 학습 Adapter 준비
- RAG 데이터 및 검색 인덱스 준비
- Hugging Face 모델 캐시 준비

모델 가중치, RAG 데이터 및 Hugging Face 캐시는 Docker 이미지에 포함하지 않고 외부 볼륨으로 관리한다.

저장소 루트에서 Python 가상환경을 활성화하고 배포 디렉터리로 이동한다.

```powershell
.\.venv\Scripts\Activate.ps1

cd .\IBMTechSupport\deployment\docker
```

## 환경변수 설정

기본 경로와 포트를 사용하는 경우 별도의 설정은 필요하지 않다.

모델, 데이터, 캐시 경로 또는 서비스 포트를 변경해야 하는 경우 다음 환경변수를 설정한다.

```powershell
$env:AGENT_MODELS_DIR = 'D:\LLMAssets\models'
$env:AGENT_DATA_DIR = 'D:\LLMAssets\data'
$env:AGENT_HF_CACHE = 'D:\HF\hub'
$env:AGENT_HOST_PORT = '8000'
```

경로는 실제 실행 환경에 맞게 변경한다.

| 환경변수 | 역할 |
|---|---|
| `AGENT_MODELS_DIR` | 모델 및 Adapter 저장 경로 |
| `AGENT_DATA_DIR` | RAG 데이터 및 검색 인덱스 경로 |
| `AGENT_HF_CACHE` | Hugging Face 모델 캐시 경로 |
| `AGENT_HOST_PORT` | 호스트 서비스 포트 |

## Docker 실행

Docker Desktop을 실행한 상태에서 다음 명령을 사용한다.

```powershell
.\start.ps1
```

배포 과정은 다음과 같다.

1. 실행 환경 및 Docker Compose 설정 검사
2. Docker 이미지 빌드
3. GPU 및 모델 자산 사전 검사
4. 컨테이너 시작
5. 서비스 Health Check

배포가 완료되면 브라우저에서 접속한다.

- Chat UI: http://localhost:8000/chat
- Health Check: http://localhost:8000/health
- Metrics: http://localhost:8000/metrics

## 서비스 관리

| 명령어 | 기능 |
|---|---|
| `.\start.ps1` | 서비스 시작 |
| `.\stop.ps1` | 서비스 종료 |
| `.\restart.ps1` | 서비스 재시작 |
| `.\status.ps1` | 서비스 상태 확인 |
| `.\logs.ps1 -Tail 20` | 최근 로그 확인 |
| `.\logs.ps1 -Console` | 컨테이너 콘솔 로그 확인 |

서비스가 실행 중인 경우 상태 확인 또는 재시작 명령을 사용한다. 재시작 과정에서는 일시적인 서비스 중단이 발생한다.

## API

| Method | Endpoint | 기능 |
|---|---|---|
| GET | `/chat` | Chat UI |
| GET | `/health` | Worker 및 서비스 상태 확인 |
| GET | `/metrics` | 운영 지표 조회 |
| POST | `/ask` | JSON 기반 질문 및 응답 |
| POST | `/ask/stream` | SSE 기반 실행 상태 및 최종 응답 |

### 질문 요청

```powershell
Invoke-RestMethod `
    -Uri http://localhost:8000/ask `
    -Method Post `
    -ContentType 'application/json' `
    -Body '{"question":"Does StoredIQ support TLS 1.2?"}'
```

### 서비스 상태 확인

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 운영 지표 확인

```powershell
Invoke-RestMethod http://localhost:8000/metrics |
    ConvertTo-Json -Depth 10
```

## 모니터링 및 로그

서비스 운영 상태를 확인하기 위해 다음 정보를 제공한다.

- GPU 및 Worker 상태
- 요청 수 및 FIFO 대기열 상태
- 요청별 대기 시간 및 추론 실행 시간
- 요청 성공, 거부 및 오류 상태
- P50 / P95 응답 지연 시간
- 요청별 JSONL 운영 로그

JSONL 로그는 Docker Volume을 통해 보존한다.

```text
/var/log/ibm-agent/agent.jsonl
```

로그 보존이 필요한 경우 `docker compose down -v` 명령을 사용하지 않는다.

## 배포 검증

배포 후 다음 항목을 확인한다.

- GPU 및 모델 로딩 정상 동작
- Chat UI 접속 및 질문 처리
- V1 / V2 모델 전환
- SSE 실행 이벤트 및 최종 응답 전달
- 잘못된 API 요청에 대한 오류 처리
- FIFO 대기열 및 Worker 상태
- 운영 지표 및 로그 기록

배포 검증 스크립트가 현재 배포 환경에 포함되어 있는 경우 다음 명령으로 통합 검증을 수행할 수 있다.

```powershell
python .\check_final_deployment.py
```

## 운영 제한사항

현재 서비스는 로컬 환경에서 실행하는 것을 기준으로 구성했다.

- 단일 GPU Worker 기반 순차 추론
- 최대 대기 요청 8개
- 대기 시간 제한 120초
- 호스트 localhost에만 서비스 공개
- 인증 및 HTTPS 미적용
- 장시간 부하 및 장애 복구 안정성에 대한 추가 검증 필요

외부 서비스로 확장하는 경우 인증, 네트워크 보안 및 운영 환경에 대한 추가 설계가 필요하다.