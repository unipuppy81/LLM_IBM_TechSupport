# 06. Tool Calling Agent (LangChain)

기존 V1은 Qwen이 검색, 문서 읽기, 최종 답변 또는 답변 거부를 선택하고 Python Harness가 실행을 관리하는 구조다. LangChain Agent 구현에서는 기존 Controller와 검색·검증 모델을 유지하고, 모델과 도구의 반복 실행을 `create_agent()`에 연결했다. Native V1은 비교 기준으로 유지한다.

## 구현 목적

- 직접 구현한 Agent 실행 루프를 LangChain의 표준 Agent 인터페이스로 전환한다.
- 기존 Controller의 제한된 선택지 기반 행동 판단과 Tool Calling 스키마를 재사용한다.
- 근거 검증, 실행 예산, 중복 호출 차단, 요청별 상태 격리 등 기존 Harness 정책을 보존한다.

## 실행 아키텍처

```mermaid
flowchart TD
    Q[사용자 질문] --> S[AgentRequestState]
    S --> A[LangChain create_agent]
    A --> M[QwenControllerChatModel]
    M --> D{행동 선택}
    D -->|Search| T[Search Tool]
    D -->|Read| R[Read Document Tool]
    T --> O[실행 결과 및 상태 갱신]
    R --> O
    O --> A
    D -->|Final| V[근거 검증]
    D -->|Refuse| X[정보 부족 응답]
    V -->|통과| F[검증된 답변 및 출처]
    V -->|실패 및 예산 잔여| S
    S -->|실행 제한 초과| E[실패 종료]
```

LangChain의 `create_agent()`가 모델 호출과 도구 실행을 반복한다. 다만 Agent 루프의 종료가 최종 답변 승인을 의미하지는 않는다. 최종 후보를 별도 검증기에 전달하고, 검증 실패 시 기존 요청 상태와 잔여 예산을 유지하여 Agent를 다시 실행한다.

## Qwen Controller 연동

`QwenControllerChatModel`은 `BaseChatModel`을 상속하는 Custom Chat Model이다. 기존 모델 프로세스의 `plan` 호출을 이용하여 행동을 생성하고, Native Controller의 `parse_action()`으로 스키마를 검증한다.

| Controller 행동 | LangChain 표현 및 처리 |
|---|---|
| Search | `AIMessage.tool_calls`에 검색 요청 생성 |
| Read | `AIMessage.tool_calls`에 문서 조회 요청 생성 |
| Final | 최종 답변 및 근거 ID 전달 |
| Refuse | `INSUFFICIENT_INFORMATION` 반환 |

`bind_tools()`는 지원 도구인 `search`, `read_document`만 허용한다. 모델이 자유 형식 JSON을 직접 생성하도록 바꾼 것이 아니라 기존 제한된 선택지 기반 Controller의 결과를 LangChain 메시지 형식으로 변환하는 구조다. 검색 결과와 읽은 근거는 실제 도구 실행 결과만 상태에 반영한다.

## 도구 및 요청 상태 관리

| 도구 | 실행 인자 | 역할 |
|---|---|---|
| `search` | query, strategy, top_k | Hybrid 또는 Stage 3 검색; 결과 ID 및 미리보기 확보 |
| `read_document` | chunk_id, offset, max_chars | 검색으로 확보한 청크의 지정 범위를 읽고 근거 ID 등록 |

검색 미리보기는 최종 답변의 근거로 인정하지 않는다. 실제로 읽은 문서만 검증 대상으로 사용할 수 있다. `AgentRequestState`는 질문, 검색 결과, 읽은 근거, 호출 이력, 중복 호출 정보, 통계 및 실행 제한을 관리한다.

| 실행 제어 항목 | 기본값 |
|---|---:|
| Controller 행동 선택 | 10회 |
| 도구 요청 (중복 포함) | 6회 |
| 연속 잘못된 행동 | 3회 |
| 근거 총길이 | 16,000자 |
| 개별 호출 제한 | 90초 |
| 질문 전체 제한 | 300초 |

Native `Limits`를 재사용하며, 그래프 재귀 제한도 별도로 설정한다. 잘못된 도구 호출과 중복 호출은 차단한다. 시간 초과 또는 백엔드 오류 발생 시 미검증 답변 및 출처를 반환하지 않는다.

## 답변 검증

최종 답변에 포함된 근거 ID가 실제로 읽은 문서에 존재하는지 검사하고 기존 NLI 및 Applicability 검증을 호출한다. 실패 사유는 다음 Controller 판단에 전달하여 추가 검색, 문서 읽기, 답변 수정 또는 거부를 선택할 수 있도록 한다. 명시적 정보 부족 거부와 시스템 오류에 따른 실패 종료를 구분한다.

## 파일 구성

`IBMTechSupport/integrations/langchain/`

| 파일 | 역할 |
|---|---|
| `agent_smoke_test.py` | LangChain Agent의 기본 도구 호출 루프 검증 |
| `agent_model.py` | Qwen Controller의 `BaseChatModel` 어댑터 |
| `agent_search.py` | Search Tool |
| `agent_read.py` | Read Document Tool |
| `agent_state.py` | 요청 상태 및 실행 제한 |
| `agent_verifier.py` | 최종 후보 근거 검증 |
| `agent_pipeline.py` | `create_agent()` 기반 전체 실행 |
| `agent_benchmark.py` | Native Agent와 실행 결과 및 성능 비교 |

## 실행 및 검증

프로젝트 루트에서 실행한다.

```powershell
python -m IBMTechSupport.integrations.langchain.agent_smoke_test
python -m IBMTechSupport.integrations.langchain.agent_pipeline --self-test
python -m IBMTechSupport.integrations.langchain.agent_pipeline --question "Does StoredIQ support TLS 1.2?"
python -m IBMTechSupport.integrations.langchain.agent_benchmark --question "Does StoredIQ support TLS 1.2?" --repeat 2 --warmup
```

자체 테스트는 모의 백엔드로 검색·읽기·검증, 거부, 검증 실패 후 재시도, 중복 호출, 실행 제한 및 시간 초과를 검사한다. 별도의 Agent 단위 테스트 코드에는 18개 테스트가 정의되어 있다. 벤치마크는 응답 일치 여부, 종료 상태, 실행 시간, Controller 호출 수 및 도구 실행 수 등을 비교한다. 이번 문서 작성 시 해당 18개 테스트의 실행 결과와 Agent 벤치마크 실측 수치는 확인하지 못했으므로 수치를 기록하지 않는다.

## 현재 운영 구성

LangChain `create_agent()` 구현은 개발 및 비교용으로 보존한다. 현재 운영 서비스의 `v1-lang` (`Tool Calling Agent (Lang)`)은 직접 구성한 LangGraph `StateGraph`를 사용한다. 두 구현은 같은 V1 Controller와 도구·검증 정책을 기반으로 하지만 실행 제어 방식이 다르다. 현재 Docker 빌드에는 LangGraph Agent와 LangChain RAG가 포함되며, 이 `create_agent()` 경로를 별도 운영 서비스로 노출하지 않는다.

LangChain Agent 도입의 목적은 실행 구조 표준화와 프레임워크 비교이며, 모델 정확도 향상 자체를 입증하는 실험은 아니다.
