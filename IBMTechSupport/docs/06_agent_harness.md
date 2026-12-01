# 06. Agent / Harness 구현 및 실험

## 정책 기반 Agent에서 LLM Tool Calling으로

초기 RAG는 단일 검색/생성/검증으로 종료했다. 정책 기반 Harness는 근거 부족·검증 실패 시 검색 전략 변경, 기술 신호를 유지한 질의 재작성 및 최대 1회 재검색을 제어한다. 질문별 상태를 분리하고 동일 근거 재생성을 방지한다. 기술적 정확성 향상과 오류 승인·비용을 함께 검토했다.

### 정책 기반 버전(역사적 실험, 서비스 버전명과 구분)

| 정책 | 설계 | 관측 결과 |
|---|---|---|
| 초기 V1 | 실패 원인별 재검색, C1 계열 승인 | val_106 C1→Agent 정답 52→54, 오거부 7→4, 불가능 응답 25→27 |
| V2 | CVE 문자열 검사, 모든 주장 NLI ≥.5 | 동일 5문항 정답 0/3, 오거부 3/3, 불가능 응답 0/2 |
| V3 | 인용문/코드 보존, 직접 원문·문맥 보완 | 전체 106건 C1 59/77→23/77 정답, 오거부 7→52, 불가능 응답 25→3 |
| V4 | input/gate/repair/full로 입력·적용성·수정·재검색 누적 | 동일 5문항 모두 정답 2/3, 오거부 1/3, 불가능 응답 0/2, F1 42.30% |

초기 V1의 val_106 비교는 재검색 12건(Hybrid 7, 재작성 Stage3 5), 승인 6, 자동 정답 2; F1 30.60→32.13%, p95 9.5445→10.9103초. 근거 혼용·Judge 오판을 확인했다. V3 전체 실험의 52오거부 중 unsupported_claim 44건, 재검색 88건. C1 정답 52와 59의 차이는 Judge 형식 정규화 전후이므로 직접 비교하지 않는다. V4의 p95(s) input 16.93/gate 16.83/repair 19.62/full 23.87; repair 성공 0/3, full 0/2. 추가 비용 대비 성능 개선 미확인; 전수 V4 평가 없음. 이 단계에서 품질 튜닝을 중단하고 도구 호출의 기능 완성으로 목표를 변경했다.

## LLM-driven Tool Calling (현재 V1 서비스)

`agent_tool_calling.py`의 Controller가 다음 행동과 인자를 선택하며 Python Harness가 정책과 실행을 담당한다. 외부 서버의 native function calling API가 아니라 로컬 모델의 제약 디코딩 및 구조 조립이다.

| 도구 호출 실험 | 방식 | 결정 |
|---|---|---|
| V1 | 자유 JSON 생성, 오류 피드백 | 잘못된 출력·호출 관측 |
| V2 | 상태별 action 제한, prefix constrained decoding | 구조적 선택 제약 추가 |
| V3 | 필드별 유한 선택지/일반 생성, Python JSON 조립 | 최종 채택 |

행동 유형은 현재 유효한 선택지, 검색 질의는 일반 텍스트, strategy/top_k는 hybrid 또는 stage3의 1~10, chunk_id는 실제 검색 ID, 읽기 시작은 0 또는 next_offset, 길이는 1000/4000/6000, evidence_id는 실제 조회된 근거로 제한한다. 답변 텍스트 생성 후 `compose_action()`으로 JSON envelope을 조립한다. `FiniteChoiceConstraint`가 허용 토큰 외 logits를 -inf로 마스킹한다. `parse_action()/validate_action()`은 중복 키/필드/타입/범위 검증, `Harness.run()`은 도구 결과 재입력과 검증/종료, `ModelProcess`는 별도 프로세스 로딩·호출·시간 초과 처리를 맡는다. 동일 tool+인자 fingerprint 실행을 차단하며 중복 요청도 예산에 포함된다. 질문별 history, found, evidence, seen, trace, stats는 초기화한다.

### 실행 정책

| 설정 | 기본값 |
|---|---:|
| max_steps | 10 |
| max_tool_calls | 6 |
| max_invalid(연속) | 3 |
| max_evidence_chars | 16,000 |
| call_timeout | 90초 |
| question_timeout / startup_timeout | 각 300초 |

승인: [02_rag.md](02_rag.md)의 C1 NLI/Applicability 임계값, 추가 YES>max(NO,UNCERTAIN), 유한 [0,1] 점수, 실제 읽은 근거 ID. V4 주장별 NLI .5, gate, repair를 그대로 이식한 것이 아니다. 서비스 요청 제한/대기 시간은 07 문서 참조.

### 실제 검증(2026-11-30)

자체 테스트 25/25: 타입·중복 키·금지 도구/잘못된 ID·조회 전 근거 사용·질문 상태 격리·실행 예산·반복 호출·프로세스 timeout·복구·토큰 제약. StoredIQ TLS 1.2 질문은 7 controller 단계, 실제 search/read 2회, 중복 read 4회, 검증 1회, answered 10.407초. 입력 근거와 답변 일치는 확인했으나 IBM 외부 원문 재검증은 아님.

| 동일 5문항 Smoke | 결과 |
|---|---:|
| Controller 호출 | 32 |
| 잘못된 Action | 3 (9.38%) |
| 도구 요청 / 실제 실행 / 성공 | 24 / 10 / 10 |
| 중복 요청 | 14 (58.33%) |
| 검증 호출 / 거부 | 3 / 1 |
| 정상 종료 | 4/5 (answered 2, model_refused 2) |
| 비정상 종료 | 1 (invalid_action_limit) |
| 평균 처리 시간 | 17.5876초 |

정상 종료는 모델의 정상 거부를 포함하고 도구 성공률과 기술 정답률은 다르다. 별도 기술 Judge 미실행. 상세 결과 `evaluate_results/agent/tool_smoke_v3.jsonl`. 후속 Serving에서 반복 read 최적화는 성능 악화로 비활성화했다(07 참조).

## 현재 서비스 관계

V1 = 위 LLM-driven Tool Calling Agent, V2 = [02_rag.md](02_rag.md)의 C1+QLoRA 고정 RAG 경로. UI 모델 메뉴의 V1/V2와 과거 Harness V1~V4 또는 Tool Calling V1~V3는 다른 버전 체계다. 현재 V2를 기본값으로 사용한다. 실행 명령은 07 문서에서 관리한다.

원본: `agent_harness.md`, `Agent_Harness_V1_V4.txt`, `Agent_Harness_V4이후_Tool_Calling_개선기록.txt`. 현재 버전 구분은 9~11단계 사용자 실행 기록 보완. 원본에 기록된 과거 패치 및 상세 문항별 분석은 별도 아카이브에 남김.
