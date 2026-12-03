# 07. QLoRA RAG (LangChain)

기존 V2 QLoRA RAG의 검색, 프롬프트 구성, 생성 및 검증 로직을 LangChain Expression Language(LCEL)로 연결했다. 새로운 검색 알고리즘이나 Adapter를 학습한 것이 아니라 Native RAG와 동일한 구성 요소를 LangChain 인터페이스로 통합한 실행 경로다.

## 구현 목적

- 기존 V2 RAG를 유지하면서 LangChain 기반 실행 경로를 추가한다.
- `BaseRetriever`, `Document`, `ChatPromptTemplate`, `Runnable` 등 표준 인터페이스를 적용한다.
- Native RAG의 입력, 출력, 근거 선택 및 검증 정책을 유지하고 동등성을 비교한다.

## 실행 아키텍처

```mermaid
flowchart TD
    Q[사용자 질문] --> R[Custom BaseRetriever]
    R --> H[기존 Hybrid Retrieval 및 Reranking]
    H --> C[Context Selection]
    C --> B{근거 존재}
    B -->|Yes| P[ChatPromptTemplate]
    P --> M[Qwen + QLoRA 생성]
    M --> V[Grounding Verification]
    V -->|승인| A[답변 및 출처 반환]
    B -->|No| X[INSUFFICIENT_INFORMATION]
    V -->|실패 또는 모델 거부| X
```

## 구성 요소

| 단계 | 구현 |
|---|---|
| Retrieval | `IBMTechSupportRetriever`가 기존 검색 엔진을 호출하고 결과를 LangChain `Document`로 변환 |
| Context | 상위 3개 검색 결과를 검사하고 중복·빈 청크 및 예산 초과 청크 제외 |
| Prompt | Native RAG와 동일한 시스템 및 사용자 프롬프트 구성 |
| Generation | 기존 Qwen2.5-1.5B-Instruct 및 QLoRA Adapter 로딩·생성 재사용 |
| Verification | 기존 NLI 및 Applicability 검증 재사용 |
| Response | 기존 V2 응답 구조로 변환 |

검색 엔진은 BM25와 Dense Retrieval, RRF, CrossEncoder Reranking 등 기존 Stage 3 검색 경로를 재사용한다. 검색 후보는 상위 10개이며 Context는 첫 3개 후보를 검사한다. 최대 입력 근거 길이는 12,000자다. 청크 ID와 원본 파일명은 `Document.metadata`로 보존한다.

## LCEL Pipeline

`create_pipeline()`에서 `RunnableLambda`, `RunnablePassthrough.assign()`, `RunnableBranch`를 조합한다. 검색, 생성 및 검증을 별도의 단계로 연결하여 GPU 작업이 순차적으로 수행되도록 한다.

```python
chain = (
    RunnableLambda(prepare_request)
    | RunnablePassthrough.assign(documents=retrieval_chain)
    | RunnablePassthrough.assign(generation=generation_chain)
    | RunnableLambda(unpack_generation)
    | RunnablePassthrough.assign(verification=verifier)
    | RunnableLambda(finalize_response)
)
```

근거가 없으면 생성 모델 로딩 및 검증을 건너뛴다. 생성 모델이 빈 답변 또는 `INSUFFICIENT_INFORMATION`을 반환하면 추가 검증 없이 거부한다. 답변 후보는 기존 V2의 두 점수 임계값을 모두 만족해야 승인된다.

| 검증 기준 | 기존 V2 임계값 |
|---|---:|
| NLI Grounding | 0.0003734179772436619 |
| Applicability YES | 0.29709747433662415 |

점수는 기존 프로젝트에서 선택한 운영 기준이며 일반적인 권장 임계값이나 보정된 정확도 확률을 의미하지 않는다. 검증된 답변에만 출처를 반환한다. RAG 출처는 모델 입력에 선택된 근거 청크이며 문장별 인용 관계를 별도로 확정한 것은 아니다.

## 파일 구성

`IBMTechSupport/integrations/langchain/`

| 파일 | 역할 |
|---|---|
| `retriever.py` | Custom Retriever |
| `context.py` | 근거 선택 및 Native 형식 변환 |
| `prompt.py` | ChatPromptTemplate |
| `model.py` | 기존 생성 모델 연동 |
| `verifier.py` | 기존 검증기 연동 |
| `pipeline.py` | LCEL 전체 파이프라인 |
| `benchmark.py` | Native RAG 대비 성능 및 응답 비교 |

## 검증 및 벤치마크

| 검증 항목 | 결과 |
|---|---|
| 파이프라인 단위 테스트 | 13/13 통과 |
| 실제 GPU 추론 | StoredIQ TLS 1.2 지원 질문 답변 및 근거 검증 통과 |
| Docker Pipeline Self Test | 통과 |
| 초기 Docker 실제 추론 | 정상 답변 확인 |

초기 Native RAG와 LangChain RAG 벤치마크는 `Does StoredIQ support TLS 1.2?` 질문을 각 경로에서 2회 실행한 결과다.

| 측정 항목 | Native | LangChain |
|---|---:|---:|
| 평균 실행 시간 | 15.764초 | 14.576초 |
| 중앙 실행 시간 | 15.764초 | 14.576초 |
| 평균 생성 시간 | 3.034초 | 2.839초 |
| 답변 반환 | 2/2 | 2/2 |

응답 비교는 2/2 일치했고 평균 실행 시간 차이는 -1.188초(-7.54%)였다. 표본이 작아 LangChain 도입으로 인한 일반적인 성능 향상을 결론 내릴 수 없다. 이후 자동 라우팅을 추가한 전체 서비스의 지연 시간과도 구분해야 한다.

초기 Docker 테스트에서는 TLS 1.9 지원 질문에 TLS 1.2 지원 사실을 반환한 사례도 확인했다. 문서와 일치하는 사실이더라도 질문의 버전에 직접 대응하지 못하는 경우가 있으므로 답변 관련성 검증은 별도 평가 대상이다. 이후 자동 라우팅 계층에 제한적인 프로토콜 버전 일치 검사를 추가했다.

## 실행 및 배포

```powershell
python -m IBMTechSupport.integrations.langchain.pipeline --self-test
python -m IBMTechSupport.integrations.langchain.pipeline --question "Does StoredIQ support TLS 1.2?"
python -m IBMTechSupport.integrations.langchain.benchmark --question "Does StoredIQ support TLS 1.2?" --repeat 2 --warmup
```

현재 서비스 ID는 `v2-lang` (`QLoRA RAG (Lang)`)이다. 초기 개발 당시 ID인 `v2-langchain`과 구분한다. Native `v2`는 그대로 유지하며, API 기본값도 `v2`다. 두 RAG 경로 모두 개발자가 정한 순서대로 수행하는 고정형 RAG이며 Agent의 동적 행동 선택을 사용하지 않는다.

`deployment/docker/build_langchain.py`를 통해 LangChain RAG와 LangGraph Agent를 동일 이미지에 포함한다. 최신 빌드와 사전 검증, 서비스 실행 및 사용자 실제 동작 확인을 완료했다. 전체 평가 데이터셋에 대한 정확도 및 장시간 처리량 검증은 별도 과제다.
