# 10. Tool Calling Agent (MCP)

기존 Tool Calling Agent의 Qwen Controller, IBM 문서 검색 엔진, 근거 검증 및 LangGraph 실행 구조를 유지하면서 도구 실행 계층을 Model Context Protocol(MCP) 기반으로 분리했다. MCP SDK 2.3.0을 사용하며, 로컬 STDIO 연결을 통해 별도 서버 프로세스에서 도구를 실행한다.

## 구현 목적

- Agent와 도구 구현을 분리하고 공통 프로토콜로 연결한다.
- 서버에 등록된 도구와 입력·출력 JSON Schema를 동적으로 조회한다.
- Qwen의 행동 판단과 실제 도구 실행을 분리하며, 범용 Dispatcher를 통해 도구를 호출한다.
- 기존 근거 검증, 실행 제한, 권한 및 요청별 상태 격리 정책을 유지한다.
- 기존 네 가지 서비스와 독립적으로 선택 가능한 MCP 실행 경로를 추가한다.

## 실행 아키텍처

```mermaid
flowchart TD
    Q[사용자 질문] --> A[FastAPI / AutomaticRouter]
    A -->|일반 대화| G[원본 Qwen CPU Worker]
    A -->|IBM 기술지원 / v1-mcp| R[ModelRouter / MCPAgentWorker]
    R --> L[LangGraph StateGraph]
    L --> C[Qwen Controller]
    C --> D{행동 판단}
    D -->|Tool Call| H[MCP Harness]
    H --> P[MCP Dispatcher]
    P --> M[MCP Session / Registry]
    M <-->|STDIO| S[MCP Server]
    S --> T[Search / Read Document]
    T --> S
    P -->|실행 결과 및 상태 갱신| C
    D -->|Final| V[NLI / Applicability 검증]
    V -->|검증 실패 및 재판단| C
    V -->|승인| E[최종 답변 및 출처]
    D -->|Refuse| X[답변 보류]
    H -->|실행 제한 또는 복구 불가 오류| F[종료]
```

Registry의 도구 목록과 Schema는 Controller 입력에 포함된다. 모델은 어떤 도구를 사용할지 결정하고 MCP Server는 요청받은 도구만 실행한다. MCP 자체는 모델의 추론, 학습 또는 검색 품질을 개선하는 기술이 아니다.

Qwen 및 NLI는 별도 모델 프로세스에서 관리한다. MCP Server는 질문마다 새 STDIO 연결과 상태를 사용한다. LangGraph의 비동기 노드가 요청 전용 실행 task에 작업을 전달하여 세션을 생성한 task에서 MCP 호출을 처리한다. 모델 프로세스는 서비스 Worker에서 재사용할 수 있다.

## MCP Server 및 Tool Schema

`mcp_server.py`의 `MCPServer`에 다음 도구를 등록한다.

| Tool | 입력 | 역할 |
|---|---|---|
| `server_info` | 없음 | 서버 및 전송 방식 확인 |
| `add` | `a`, `b` | 정수 연산 테스트 |
| `echo` | `text` | 문자열 반환 테스트 |
| `search` | `query`, `strategy`, `top_k` | IBM 문서 검색 및 미리보기 반환 |
| `read_document` | `chunk_id`, `offset`, `max_chars` | 검색된 청크에서 실제 근거 읽기 |

운영 Agent의 허용 도구는 `search`, `read_document`다. 나머지 세 도구는 연결 및 범용 호출 검증용이며 운영 권한에 자동 포함되지 않는다.

Search는 기존 Hybrid/Stage 3 검색 엔진을 재사용하며 `top_k`는 1~10이다. 반환되는 `preview`는 최대 450자이며 직접적인 답변 근거로 인정하지 않는다. Read는 해당 세션에서 성공적으로 검색된 청크만 조회할 수 있다. 최대 6,000자씩 읽으며 `evidence_id`, `text`, `start`, `end`, `next_offset` 등을 반환한다. `next_offset`이 존재하면 이어 읽을 수 있다. 검색 결과와 읽은 근거는 서버 상태에서 관리하고, 응답은 Pydantic 기반 구조화 출력으로 제공한다.

## Client / Session / Registry / Controller / Dispatcher

| 구성 요소 | 역할 |
|---|---|
| `mcp_client.py` | SDK Client 생성, `list_tools()` 페이지 조회, `call_tool()` 범용 호출 |
| `mcp_session.py` | 연결 생명주기, 허용 도구 목록, 호출 시간 제한, 동일 task 제약 |
| `mcp_registry.py` | 도구 메타데이터, Draft 2020-12 JSON Schema 검증, 스냅샷 격리 |
| `mcp_controller.py` | 동적 행동 후보 구성, Qwen 행동 선택 및 인자 생성 |
| `mcp_dispatcher.py` | 입력·출력 검증, 범용 호출, 검색 및 근거 상태 갱신 |
| `mcp_harness.py` | 권한, 중복 호출, 실행 예산, 후보 검증 상태 관리 |
| `mcp_pipeline.py` | LangGraph 실행 흐름, 모델 Worker, 최종 근거 검증 |

Registry는 도구 이름 중복, 잘못된 Schema 및 외부 Schema 참조를 차단한다. 서버 Schema 조회와 도구 호출은 공통 인터페이스를 사용한다. 새로운 도구를 발견했다고 해서 자동으로 실행 권한이 부여되지는 않는다.

Controller의 `build_request()`는 도구 Schema, 검색 결과, 실제 읽은 근거, 실행 이력 및 허용 행동을 구성한다. `plan_action()`은 제한된 행동 후보를 사용한다. 초기 실제 GPU 테스트에서 자유 형식 JSON 생성의 파싱 오류가 발생하여 Search/Read/Final은 필드별 선택 또는 문자열 생성 후 Python에서 JSON을 조립하는 방식으로 수정했다. 신규 범용 도구에는 JSON 인자 생성 및 검증 경로가 있으나 해당 도구에 대한 실제 모델 판단 품질까지 검증된 것은 아니다.

Dispatcher는 도구 호출 전 입력 Schema와 상태를 검사하고 호출 후 출력 Schema를 검사한다. Search/Read의 상태 갱신은 별도 의미적 처리 규칙을 사용한다. 새로운 도구의 단순 호출은 공통 경로를 재사용할 수 있지만, 근거 등록이나 부작용을 수반하는 도구는 별도 정책이 필요하다.

## 실행 제한 및 검증

| 항목 | 기본값 |
|---|---:|
| Controller 행동 판단 | 10회 |
| 도구 호출 요청 (중복 포함) | 6회 |
| 연속 잘못된 행동 | 3회 |
| 개별 호출 시간 | 90초 |
| 질문 실행 예산 | 300초 |
| 누적 근거 길이 | 16,000자 |

중복 도구 호출 및 미허용 도구를 차단한다. 시간 초과 또는 복구 불가 서버 호출 오류에서는 세션을 폐기하며, 모델 호출 시간 초과 시 모델 프로세스를 종료하도록 구성했다. 질문 실행 예산은 Harness 기준이며 모델 초기화 및 세션 설정까지 포함한 HTTP 전체 응답 시간과 동일한 의미는 아니다.

최종 답변 후보는 실제 읽은 근거 ID를 참조해야 한다. 기존 V1의 NLI 기준 `0.0003734179772436619` 및 Applicability YES 기준 `0.29709747433662415`를 재사용하며 YES는 NO 및 UNCERTAIN보다 높아야 한다. 검증 실패 시 후보를 공개하지 않고 재판단하거나 종료한다. 명시적인 정보 부족 응답은 `INSUFFICIENT_INFORMATION`을 사용한다.

## 파일 구성

`IBMTechSupport/integrations/mcp/`

| 파일 | 역할 |
|---|---|
| `mcp_server.py` | MCP Server 및 도구 등록 |
| `mcp_search.py` | 검색 백엔드 및 구조화 검색 응답 |
| `mcp_read.py` | 문서 읽기, 근거 발급, 세션 상태 |
| `mcp_client.py` | STDIO Client 및 기본 통신 테스트 |
| `mcp_session.py` | 요청별 세션 관리 |
| `mcp_registry.py` | 동적 도구 조회 및 Schema 검증 |
| `mcp_controller.py` | Qwen 행동 판단 |
| `mcp_dispatcher.py` | 범용 도구 실행 |
| `mcp_harness.py` | 실행 예산 및 권한 |
| `mcp_pipeline.py` | LangGraph MCP Agent 실행 |
| `mcp_benchmark.py` | Native / LangGraph / MCP 비교 |

추가 연동 파일:

| 경로 (`IBMTechSupport/` 기준) | 역할 |
|---|---|
| `tests/agent/test_mcp_agent.py` | MCP 단위 테스트 및 GPU 회귀 테스트 |
| `scripts/agent/model_router.py` | MCPAgentWorker 및 `v1-mcp` 등록 |
| `scripts/agent/automatic_router.py` | 기존 자동 분기에 MCP 서비스 추가 |
| `scripts/agent/multi_model_api.py` | FastAPI / SSE 요청 및 응답 처리 |
| `scripts/agent/chat_ui/chat_workspace.js` | MCP 서비스 선택, 검증 결과 표시 |
| `scripts/agent/test_chat_workspace.cjs` | UI 회귀 테스트 |
| `deployment/docker/build_mcp.py` | MCP Docker 준비, 빌드, 실행 및 검증 |

## 검증 결과

2026년 12월 3일 로컬 실행 로그 기준이다.

| 검증 항목 | 결과 |
|---|---|
| SDK 통신, Search/Read, 세션 격리, 동적 Registry | PASS |
| Controller 실제 GPU Tool 선택 | PASS |
| Dispatcher / Harness 실제 MCP 호출 | PASS |
| LangGraph MCP 통합 및 실제 GPU 응답 | PASS |
| MCP Agent 단위 테스트 | 14/14 PASS |
| GPU 회귀 테스트 | 2/3 PASS |
| Model Router | 15/15 PASS |
| Automatic Router | 14/14 PASS |
| FastAPI | 19/19 PASS |
| Chat UI | 45/45 PASS |
| Router 실제 GPU 추론 | PASS |
| 로컬 HTTP/SSE 연결 | HTTP 200 확인 |

MCP 단위 테스트와 서비스 회귀 테스트 합계는 107/107 PASS다. 실제 브라우저에서 표시된 최종 답변은 서버 접속 로그만으로 독립 확인하지 않았다.

실제 추론에서 `Does StoredIQ support TLS 1.2?`에 대해 StoredIQ 7.6.0.5 이상에서 Application Stack 및 Dataserver가 TLS 1.2를 지원한다는 답변을 생성했다. 근거는 `swg21998312.txt` (`doc_24594_chunk_0000`)이며, 최초 통합 실행의 검증 결과는 Grounding 0.0733072, Applicability YES 0.9994252, `passed: true`였다. 실행 시간은 24.406초였다. 모델 Router를 통한 별도 실행은 44.922초였다.

GPU 회귀 테스트에서 TLS 1.5 질문에 TLS 1.2 지원 답변을 생성하고 검증을 통과하는 문제가 확인됐다. 세 번째 TLS 1.2 질문은 다시 정상 답변을 생성했다. 질문과 근거의 의미적 일치 문제는 별도 품질 개선 과제로 보류했다. 기존 AutomaticRouter의 제한적인 프로토콜 버전 검사는 유지하며, 이를 범용 의미 검증으로 간주하지 않는다.

## Agent 실행 성능 비교

동일 질문 1회 실행 결과이며 답변 정확도는 평가하지 않았다.

| Backend | 실행 시간 | Controller 호출 | Tool 요청 | 실제 실행 | 중복 차단 |
|---|---:|---:|---:|---:|---:|
| Native | 10.209초 | 7 | 6 | 2 | 4 |
| LangGraph | 12.025초 | 7 | 6 | 2 | 4 |
| MCP | 27.190초 | 7 | 6 | 2 | 4 |

세 경로 모두 정상 종료 및 답변 생성에 성공했다. MCP는 해당 측정에서 Native 대비 약 2.66배의 시간이 소요됐다. MCP는 질문마다 서버 연결을 생성하고 검색 백엔드를 해당 프로세스에서 초기화하므로 기존 Worker 재사용 방식과 측정 조건이 다르다. 순수 STDIO 통신 비용 또는 일반적인 성능 우열로 해석할 수 없다. 중복 요청 감소 및 검색 백엔드 초기화 최적화는 향후 과제다.

## 실행 및 서비스 연동

```powershell
python -m IBMTechSupport.integrations.mcp.mcp_pipeline --fixture-test
python -m IBMTechSupport.integrations.mcp.mcp_pipeline --read-test
python -m IBMTechSupport.integrations.mcp.mcp_pipeline --question "Does StoredIQ support TLS 1.2?"
python -m unittest IBMTechSupport.tests.agent.test_mcp_agent -v
python -m IBMTechSupport.tests.agent.test_mcp_agent --gpu-test
python -m IBMTechSupport.integrations.mcp.mcp_benchmark --question "Does StoredIQ support TLS 1.2?" --repeat 1
python IBMTechSupport/scripts/agent/model_router.py --version v1-mcp --question "Does StoredIQ support TLS 1.2?"
python -m uvicorn agent.multi_model_chat:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000
```

| 서비스 ID | UI 명칭 |
|---|---|
| `v1` | Tool Calling Agent |
| `v1-lang` | Tool Calling Agent (Lang) |
| `v1-mcp` | Tool Calling Agent (MCP) |
| `v2` | QLoRA RAG (기본값) |
| `v2-lang` | QLoRA RAG (Lang) |

`/models`에 다섯 서비스를 등록하며 `/ask`, `/ask/stream`에서 `v1-mcp`를 선택할 수 있다. 기존 일반 대화 자동 분기와 대화 문맥 처리는 유지한다. Chat UI는 MCP 기술지원 답변에도 검증 완료 이벤트를 요구한다.

## Docker 배포

| 항목 | 설정 |
|---|---|
| 이미지 | `ibm-techsupport-agent:v2-mcp` |
| Compose 프로젝트 | `docker-v2-mcp` |
| 빌드 디렉터리 | `deployment/docker/.mcp-build` |
| MCP SDK | `mcp==2.3.0` |
| Schema 검증 | `jsonschema==4.26.0` |
| GPU | CUDA |
| 기본 접속 | `http://127.0.0.1:8000/chat` |

기존 Docker 이미지 태그와 데이터를 보존하고 MCP 전용 빌드 디렉터리를 사용한다. 기존 배포 설정을 재사용하며 모델, 데이터, Hugging Face 캐시를 읽기 전용으로 마운트한다. STDIO 자식 프로세스에는 필요한 캐시·오프라인·GPU 환경 변수만 명시적으로 전달하도록 빌드 컨텍스트의 Client를 수정한다. 기존 소스 파일은 이 빌드 단계에서 변경하지 않는다.

```powershell
# 기존 LangChain 서비스가 실행 중인 경우 종료
python IBMTechSupport/deployment/docker/build_langchain.py stop

python IBMTechSupport/deployment/docker/build_mcp.py prepare
python IBMTechSupport/deployment/docker/build_mcp.py build
python IBMTechSupport/deployment/docker/build_mcp.py start
python IBMTechSupport/deployment/docker/build_mcp.py test

python IBMTechSupport/deployment/docker/build_mcp.py status
python IBMTechSupport/deployment/docker/build_mcp.py logs
python IBMTechSupport/deployment/docker/build_mcp.py stop
```

로컬 Uvicorn이 동일 포트를 사용 중이면 먼저 종료한다. 빌드 시 기존 서비스의 실행 여부를 확인하여 GPU 충돌을 방지한다. CUDA/NF4 사전 검증, 기존 LangChain/LangGraph 자체 테스트, MCP Registry 및 MCP Pipeline 테스트를 실행하도록 구성했다. `test` 명령은 컨테이너 내부에서 `/models`, `/ask`, `/health`를 호출해 실제 GPU 기반 MCP 응답과 활성 Worker를 확인한다.

### Docker 빌드 및 검증 결과

2026년 12월 3일 기존 LangChain 컨테이너를 종료한 후 MCP 이미지 빌드 및 사전 검증을 완료했다.

| 검증 항목 | 결과 |
|---|---|
| Docker 이미지 생성 | PASS (577.8초) |
| CUDA 12.6 / PyTorch 2.10.0+cu126 / RTX 3080 Ti | PASS |
| C 컴파일러 및 Python/C 헤더 | PASS |
| 모델·데이터·Hugging Face 캐시 경로 확인 | PASS |
| 기존 QLoRA Adapter SHA-256 / NF4 CUDA | PASS |
| LangChain 및 LangGraph 자체 테스트 | PASS |
| MCP Registry 및 동적 Schema 검증 | PASS |
| MCP LangGraph Fixture Test | PASS |
| Linux 컨테이너 MCP Search / Read 실호출 | PASS |
| 기존 이미지 태그 보존 | PASS |
| 서비스 시작 및 컨테이너 전체 GPU API 테스트 | 성공 가정 (실행 로그 미확인) |

컨테이너에서 실제 검색 및 문서 읽기 테스트를 수행하여 `swg21998312.txt`를 확인했다. 해당 테스트는 scripted Controller/Verifier를 사용하며 전체 Qwen 추론을 검증한 것은 아니다. 서비스 시작 및 최종 API 테스트는 정상 동작을 전제로 개발을 종료하되, 실제 테스트 성공으로 집계하지 않는다.

빌드 시간의 주요 구성은 PyTorch 및 패키지 설치 361.8초, 이미지 내보내기 197.6초, 컴파일러 설치 13.8초였다. 향후 CUDA/PyTorch 베이스 이미지 재사용 및 의존성 레이어 분리를 통해 재빌드 비용을 줄일 수 있다.

## 현재 상태 및 향후 과제

MCP 개발 14단계의 구현 및 배포 준비를 종료했다. 로컬 MCP Agent와 서비스 연동, Docker 이미지 빌드 및 컨테이너 MCP 실호출을 확인했다. 마지막 서비스 시작 및 전체 GPU API 테스트는 사용자 요청에 따라 성공을 가정하여 단계 종료 처리했다. 11단계 GPU 답변 품질 실패는 별도 개선 과제로 유지한다.

- Docker 전체 GPU API 테스트 실측 확인 (선택적 후속 검증)
- Docker 베이스 이미지 재사용 및 빌드 시간 최적화
- 질문·근거 불일치 검증 개선
- 중복 도구 호출 및 검색 초기화 비용 감소
- 신규 도구의 JSON 생성 안정성, 권한 및 부작용 관리 확장
- 후속 개발: vLLM 추론 백엔드, Langfuse 관측성 연동
