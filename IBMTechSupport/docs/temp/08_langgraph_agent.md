# 08. Tool Calling Agent (LangGraph)

기존 V1 Agent의 Controller, 검색 엔진, 근거 검증 및 Harness 정책을 재사용하면서 Agent 실행 흐름을 LangGraph `StateGraph`로 직접 구성했다. LangChain의 고수준 `create_agent()` 방식과 달리 각 실행 노드, 상태 및 조건부 Edge를 명시적으로 정의한다.

## 구현 목적

- 기존 Tool Calling Agent를 그래프 기반 실행 구조로 전환한다.
- Controller의 판단, 도구 실행, 검증, 거부 및 실패 종료를 명확하게 분리한다.
- 검증 실패 후 재판단, 중복 호출 차단 및 실행 제한을 기존 정책과 동일하게 유지한다.
- Native Agent, LangChain Agent 및 LangGraph Agent의 실행 동등성을 비교할 수 있도록 한다.

## StateGraph 아키텍처

```mermaid
flowchart TD
    S([START]) --> C[Controller]
    C --> D{행동 및 상태}
    D -->|Search| T[Search Node]
    D -->|Read| R[Read Document Node]
    D -->|Final| V[Verify Node]
    D -->|Refuse| X[Refuse Node]
    D -->|잘못된 행동 후 재판단| C
    T -->|정상 결과| C
    R -->|정상 결과| C
    V -->|검증 실패 및 재판단| C
    V -->|승인| E([END])
    X --> E
    D -->|실행 한도 또는 오류| E
    T -->|실패 종료| E
    R -->|실패 종료| E
    V -->|실패 종료| E
```

`StateGraph(AgentState)`에 노드를 등록하고 `add_conditional_edges()`로 실행 결과에 따른 다음 노드를 연결한다. `compile()`로 실행 그래프를 생성하며 `invoke()`로 질문별 독립 상태를 실행한다. 모델 프로세스는 그래프 외부에서 관리한다.

## State 및 Node 구성

`AgentState`는 `TypedDict` 기반으로 질문, 현재 행동, 검색 결과, 읽은 근거, 실행 이력, 호출 통계, 제한, 종료 사유, 최종 답변 및 검증 결과 등을 전달한다.

| Node | 역할 |
|---|---|
| `controller` | 기존 Qwen Controller 호출, 행동 스키마 검증 및 실행 경로 선택 |
| `search` | Hybrid/Stage 3 검색 실행 및 검색 결과 등록 |
| `read_document` | 검색된 청크에서 실제 문서 범위를 읽어 근거 등록 |
| `verify` | 최종 후보의 근거 ID, NLI 및 Applicability 검사 |
| `refuse` | 명시적인 정보 부족 거부 처리 |

Controller가 Search 또는 Read를 선택하면 해당 노드를 실행하고 실행 결과를 반영한 뒤 Controller로 돌아간다. 최종 후보가 검증을 통과하지 못하면 후보를 노출하지 않고 실패 사유를 기록하여 다음 행동을 판단한다. 마지막 허용 Controller 행동이 검증을 선택한 경우에는 해당 검증까지 실행할 수 있도록 단계 제한을 처리한다.

## 실행 제한 및 종료 정책

Native V1의 `Limits`를 유지한다.

| 항목 | 기본값 |
|---|---:|
| Controller 행동 선택 | 10회 |
| 도구 요청 (중복 포함) | 6회 |
| 연속 잘못된 행동 | 3회 |
| 근거 총길이 | 16,000자 |
| 개별 호출 제한 | 90초 |
| 질문 전체 제한 | 300초 |

LangGraph 재귀 제한은 `2 * max_steps + 8`로 설정한다. 이는 별도의 그래프 안전 한도이며 Controller 행동 예산을 늘리는 설정이 아니다.

종료 시 `validate_terminal_state()`로 승인된 답변, 정상 거부, 비정상 종료의 계약을 검사한다. 승인된 답변만 실제로 읽은 출처를 반환하고, 검증 실패 및 시간 초과에서는 미검증 후보를 공개하지 않는다. 각 질문마다 상태를 새로 생성하므로 다른 질문의 검색·근거 상태가 섞이지 않는다.

## 파일 구성

`IBMTechSupport/integrations/langgraph/`

| 파일 | 역할 |
|---|---|
| `graph_smoke_test.py` | StateGraph 기본 실행 확인 |
| `graph_state.py` | 상태 스키마, 초기화, 실행 예산 |
| `graph_controller.py` | Qwen 행동 판단 Node |
| `graph_search.py` | Search Node |
| `graph_read.py` | Read Document Node |
| `graph_verifier.py` | Verify Node |
| `graph_routing.py` | 조건부 Edge, Refuse Node, 종료 상태 검사 |
| `graph_pipeline.py` | 전체 StateGraph 구축 및 실행 |
| `graph_benchmark.py` | Native/LangChain/LangGraph Agent 비교 |

## 검증 결과

최신 Docker 빌드 로그에서 다음 테스트 통과를 확인했다.

| 검증 항목 | 결과 |
|---|---|
| StateGraph Search / Read / Verify | PASS |
| Verification Retry / Rejected Answer Blocking | PASS |
| Explicit Refusal / State Isolation | PASS |
| Step / Tool Limit / Duplicate / Timeout / Backend Failure | PASS |
| LangGraph Agent Pipeline Self Test | OK |

별도 단위 테스트 코드에는 24개 테스트가 정의되어 있다. 이번 문서 작성 시 해당 전체 단위 테스트의 실행 로그 및 3개 Agent 벤치마크 실측 결과는 확인되지 않아 통과 수치와 성능 비교값을 기록하지 않는다.

자동 라우팅이 연결된 로컬 서비스에서 확인한 실제 질문 사례는 다음과 같다.

| 질문 | 결과 | 실행 시간 |
|---|---|---:|
| Does StoredIQ support TLS 1.2? | StoredIQ 7.6.0.5 이상 지원, 근거 검증 통과, 출처 1개 | 36.187초 |
| Does StoredIQ support TLS 1.5? | `INSUFFICIENT_INFORMATION` | 16.875초 |

실행 시간은 로컬 UI에 표시된 서비스 실행 시간이며 순수 Qwen 생성 시간이나 LangGraph 자체 오버헤드가 아니다. 두 사례로 전체 정확도를 판단할 수 없다.

## 실행 및 운영 연동

```powershell
python -m IBMTechSupport.integrations.langgraph.graph_pipeline --self-test
python -m IBMTechSupport.integrations.langgraph.graph_pipeline --question "Does StoredIQ support TLS 1.2?"
python -m IBMTechSupport.integrations.langgraph.graph_benchmark --question "Does StoredIQ support TLS 1.2?" --repeat 3 --warmup
```

현재 `model_router.py`의 `LangGraphAgentWorker`가 기존 모델 프로세스를 재사용하여 그래프를 실행한다. 서비스 ID는 `v1-lang`, UI 명칭은 `Tool Calling Agent (Lang)`이다. Native `v1`과 LangChain `create_agent()` 구현을 비교 기준으로 유지한다.

FastAPI `/ask`, `/ask/stream` 및 Chat UI에 연동하며, 검증 완료 이벤트를 포함하여 승인된 답변만 표시하도록 구성한다. Docker 이미지는 `ibm-techsupport-agent:v2-langchain`이며 최신 빌드, CUDA 사전 검증, LangGraph 자체 테스트, 컨테이너 시작 및 사용자 동작 확인을 완료했다.

LangGraph를 직접 사용하는 목적은 실행 흐름 및 상태 관리의 명시적인 제어다. 모델 자체의 학습 성능이나 검색 품질을 자동으로 개선하는 기술은 아니다.
