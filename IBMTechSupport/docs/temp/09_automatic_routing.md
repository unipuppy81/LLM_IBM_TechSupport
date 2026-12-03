# 09. 일반 대화 및 IBMTechSupport 자동 분기

기존 기술지원 서비스는 IBM 문서를 기반으로 답변하도록 설계되어 일반 대화에도 정보 부족 응답을 반환할 수 있었다. 원본 Qwen2.5-1.5B-Instruct를 활용한 질문 분류 및 일반 대화 경로를 추가하고, IBM 기술지원 질문만 사용자가 선택한 Agent/RAG 서비스로 전달하도록 구성했다.

## 실행 아키텍처

```mermaid
flowchart TD
    Q[사용자 질문 및 최근 대화] --> A[FastAPI 요청 대기열]
    A --> C[AutomaticRouter]
    C --> M[일반 CPU Worker / Qwen 원본 모델]
    M --> D{질문 분류}
    D -->|general| G[일반 대화 생성]
    D -->|ibm_support| H{문맥 의존 여부}
    H -->|독립 질문| T[기존 질문]
    H -->|후속 질문| R[독립 검색 질문 재작성]
    R -->|재작성 성공| T
    R -->|문맥 해결 실패| X[답변 보류]
    T --> S[선택된 기술지원 서비스]
    S --> V[기존 검색 및 근거 검증]
    V --> F[답변 또는 거부]
    G --> U[일반 답변]
```

문맥 의존 여부는 실제 분류 전에 판단되며, 위 그림은 전체 분기와 후속 질문 처리 관계를 요약한 것이다. 일반 대화에는 검색 문서, QLoRA Adapter 및 기술지원 근거 검증을 사용하지 않는다. 기술지원 질문은 기존 서비스로 전달하고 해당 경로의 검증 정책을 그대로 적용한다.

## 질문 분류

`general_chat.py`의 `GeneralChat`은 원본 Qwen 모델을 재사용한다. 별도의 분류기 학습이나 Fine-tuning 없이 System Prompt와 A/B 토큰의 다음 토큰 로그잇을 이용하여 분류한다.

| 레이블 | 의미 |
|---|---|
| A / `general` | 인사, 일반 지식, 번역, 비 IBM 기술 질문, Assistant 역할, 단순 연결 테스트 |
| B / `ibm_support` | IBM 제품 및 기술지원 질문, IBM 관련 후속 질문 |

A와 B 로그잇에 대해서만 Softmax를 적용하여 두 후보 간 상대 점수를 계산한다. `general_score >= 0.65`이면 일반 대화, 그 미만이면 IBM 기술지원 경로를 선택한다. 이 값은 임시 분기 기준이며 실제 분류 정답 확률로 보정된 수치는 아니다.

대화 이력이 존재하면 먼저 현재 질문이 독립 질문인지 문맥 의존 질문인지 판단한다. 독립 질문이면 이전 주제를 분류 입력에 포함하지 않고, 의존 여부가 불확실하면 최근 대화 한 쌍을 참조한다. 따라서 IBM 대화 중에도 명시적인 다른 주제로 전환할 수 있다.

## 일반 대화 모델

일반 대화와 분류는 원본 Qwen2.5-1.5B-Instruct를 사용한다. 운영 `AutomaticRouter`에서는 CPU Worker를 필요할 때 생성하고 재사용하며 기존 기술지원 GPU Worker와 분리한다. 일반 대화 프롬프트는 IBMTechSupport 프로젝트의 Assistant라는 역할, 공식 IBM 담당자가 아니라는 점, 사용자 언어에 맞춘 간결한 응답 및 검색 자료가 없다는 한계를 명시한다.

생성된 새 토큰만 디코딩한다. 일반 대화 생성은 최대 192토큰이며 생성 한도에 도달하면 가능한 완료된 내용과 길이 제한 안내를 반환한다. 일반 대화에는 문서 기반 검증 점수나 출처를 부여하지 않는다.

## 대화 문맥 및 질문 재작성

| 항목 | 제한 |
|---|---:|
| 현재 질문 길이 | 6,000자 |
| 전달 대화 이력 | 최신 4개 완결된 대화 쌍 (8개 메시지) |
| 이력 총길이 | 12,000자 |
| 모델 입력 토큰 | 8,192개 |
| 일반 대화 문맥 사용 | 필요한 경우 최근 2개 대화 쌍 |
| 검색 질문 재작성 | 최대 128 생성 토큰 / 1,500자 |

이전 사용자 질문을 활용하여 문맥 의존 기술 질문을 독립적으로 검색 가능한 질문으로 재작성한다. 이전 Assistant 답변은 사실 또는 검색 근거로 재사용하지 않는다.

예시:

```text
이전 질문: Does StoredIQ support TLS 1.2?
현재 질문: 그럼 1.5는?
재작성 질문: Does StoredIQ support TLS 1.5?
```

명시적인 버전 후속 질문은 제한적인 패턴 기반 치환을 우선 적용한다. 그 외에는 원본 Qwen 모델로 재작성하고 숫자, 기술 식별자 및 출력 형식을 검사한다. 문맥이 불충분하거나 재작성 검증에 실패하면 일반 답변으로 우회하거나 불완전한 검색을 수행하지 않고 `INSUFFICIENT_INFORMATION`을 반환한다. 이 검사는 의미적 동등성을 완전히 보장하지 않는다.

자동 라우팅 계층은 일부 명시적인 프로토콜 지원 질문에 대해 요청 버전이 답변에 누락되었는지도 검사한다. 불일치가 확인되면 근거 검증을 통과한 답변이라도 보류한다. 모든 제품 및 버전 적용 조건을 판별하는 범용 검증기는 아니다.

## 서비스 Routing 및 API

일반 대화 경로는 별도의 선택 서비스 ID로 노출하지 않는다. 사용자가 선택한 기술지원 서비스 ID는 유지하고, 실제 실행 경로를 `route`로 전달한다.

| ID | 기술지원 실행 경로 |
|---|---|
| `v1` | Native Tool Calling Agent |
| `v1-lang` | LangGraph Tool Calling Agent |
| `v2` | Native QLoRA RAG (기본값) |
| `v2-lang` | LangChain QLoRA RAG |

`AutomaticRouter`는 분류 결과에 따라 일반 대화 또는 기존 `ModelRouter`를 호출한다. 기존 기술지원 Worker의 직렬 실행 및 전환 정책은 유지한다. 일반 CPU Worker는 분리되어 있지만 요청 처리는 직렬화된다. 오류 발생 시 다른 서비스로 자동 우회하지 않는다.

FastAPI 요청은 `question`, `version`, `history`를 받는다. `/ask` 및 `/ask/stream` 응답은 선택한 서비스 ID와 `route`, `classification`, `technical_question` 등 실제 분기 메타데이터를 구분한다. SSE에는 분류 시작, 경로 선택, 필요한 경우 질문 재작성 이벤트가 추가된다. 일반 답변에는 기술지원 검증 데이터나 출처가 없어야 하고, 기술지원의 정상 답변은 유효한 출처를 포함해야 한다.

Chat UI는 일반 답변과 근거 검증된 기술지원 답변을 서로 다르게 표시한다. 브라우저의 대화 이력은 대화별로 분리하며 완료된 대화만 제한된 범위로 전달한다. 재작성된 기술 질문과 실제 답변 보류 내용은 후속 질문의 문맥에 반영한다.

## 파일 구성

`IBMTechSupport/scripts/agent/`

| 파일 | 역할 |
|---|---|
| `general_chat.py` | 분류, 일반 대화, 문맥 의존 판단 및 재작성 |
| `automatic_router.py` | 일반 CPU Worker 관리 및 자동 분기 |
| `model_router.py` | 기술지원 서비스 Worker 선택 및 관리 |
| `multi_model_api.py` | FastAPI, FIFO 대기열, SSE, 요청·응답 검증 |
| `chat_ui/chat_workspace.js` | 일반/기술지원 표시 및 대화 이력 |
| `chat_ui/chat_workspace.html` | Chat UI 구성 |
| `test_chat_workspace.cjs` | UI 프로토콜 및 대화 관리 테스트 |

## 검증 및 개선

초기 로컬 통합 테스트 결과:

| 입력 | 실행 경로 및 결과 |
|---|---|
| test | 기술지원으로 잘못 분류되어 답변 보류 |
| 야 | 일반 대화, 인사 |
| 니 누군데 | 일반 대화, 역할 설명 부정확 |
| Does StoredIQ support TLS 1.2? | LangGraph Agent, 근거 검증 통과 |
| Does StoredIQ support TLS 1.5? | LangGraph Agent, 답변 보류 |
| 너 뭐하는건데 | 일반 대화, 역할 설명 |

초기 테스트에서 확인한 오분류 및 모델 정체성 문제를 해결하기 위해 분류 프롬프트와 일반 대화 프롬프트를 수정했다. 단순 테스트 입력, Assistant 역할 질문, 이전 IBM 대화 이후의 주제 전환 사례를 추가하였다. 최신 `general_chat.py`에는 32개의 분류 점검 사례가 정의되어 있으며 독립적인 평가 데이터셋은 아니다. 개선 후 사용자가 정상 동작을 확인했으나 전체 32문항의 실제 모델 정답률 출력은 확인되지 않았다.

| 검증 항목 | 결과 |
|---|---|
| 자동 라우팅 UI 단위 테스트 | 42/42 통과 |
| 로컬 FastAPI 및 SSE | 정상 동작 확인 |
| 분류 및 역할 프롬프트 개선 후 | 사용자 동작 확인 |
| 최신 Docker 빌드 및 사전 검증 | 통과 |
| 최신 Docker 컨테이너 상태 | healthy |
| 최신 Docker 실제 동작 | 사용자 확인 |

## 실행 및 배포

```powershell
python IBMTechSupport/scripts/agent/general_chat.py --self-test
python IBMTechSupport/scripts/agent/general_chat.py --evaluate --device cpu
node --test IBMTechSupport/scripts/agent/test_chat_workspace.cjs
python -m uvicorn agent.multi_model_chat:app --app-dir IBMTechSupport/scripts --host 127.0.0.1 --port 8000
```

Docker 배포는 로컬 서버를 먼저 종료한 후 실행한다. 기존 Compose 서비스가 동일 포트 또는 GPU를 사용 중이면 해당 서비스를 종료해야 한다.

```powershell
python IBMTechSupport/deployment/docker/build_langchain.py stop
python IBMTechSupport/deployment/docker/build_langchain.py build
python IBMTechSupport/deployment/docker/build_langchain.py start
python IBMTechSupport/deployment/docker/build_langchain.py status
```

최신 배포 환경: LangChain 1.5.0, LangChain Core 1.8.1, LangGraph 1.2.22, PyTorch 2.10.0+cu126, CUDA 12.6, RTX 3080 Ti. Native Docker 이미지 태그는 보존하고 `ibm-techsupport-agent:v2-langchain` 이미지를 갱신했다. 마지막 빌드 시간은 약 29.3초(기존 레이어 캐시 사용)였다.

## 남은 평가 과제

분류 정확도, 잘못된 일반 대화 분기, 문맥 재작성의 의미 보존, 기술지원 답변 정확도 및 CPU 분류 비용은 별도의 평가 대상이다. 일반 대화와 기술지원 경로를 구분하는 기능 및 배포의 정상 동작이 전체 질문에 대한 정확성을 보장하는 것은 아니다.
