# 02. RAG 생성·근거 검증 개선

## 문제 정의

Qwen2.5-1.5B-Instruct를 사용한다. 초기 RAG(val_clean 135)는 EM 0%, Token F1 16.52%, 오거부 50%, 불가능 응답 35.56%, 전체 464.783초, peak 3.543 GiB였다. 90개 답변 가능 문항 중 30개는 정답 문서 미검색, 26개는 정답 문서 검색 후 거부가 관측됐다. Evidence Judge를 끄면 F1 28.79%, 오거부 0%, 불가능 응답 97.78%로 변했다. 프롬프트·1.5B/3B Judge·주변 청크 확장·제목 추가·생성 프롬프트 비교로 충분한 개선을 확보하지 못했다.

Stage2 + Answerability Judge V3는 Hit@5 85.71%를 유지했으나 기존 Stage2 대비 기술 정답률 72.73→57.14%, F1 32.01→28.49%, 오거부 10.39→24.68%, 불가능 응답 82.76→34.48%, 근거 충실도 35.48→70.59%였다. 이후 Strict는 더 강한 생성 전 제한을 적용했고 과도한 거부를 개선할 필요가 생겼다.

## Strict 재판정 및 A/B 비교

초기 진단 52건 거부와 전체 재평가 48건 거부는 서로 다른 실행이다. 초기 검토 18문항 중 11건은 충분한 근거에도 Top5/Top10 NO였다. 재판정은 기존 최종 차단 직전에 1회만 적용하고 기존 생성기·Verifier를 유지했다. `val_106`의 자동 CORRECT_SYSTEM 결과:

| 방식 | 기술 정답/77 | 오거부/77 | 불가능 응답/29 |
|---|---:|---:|---:|
| Base | 40 | 15 | 20 |
| Strict | 25 | 48 | 6 |
| Verbatim(직접 인용) | 25 | 48 | 6 |
| Passages(원문 구간) | 25 | 48 | 6 |
| Sections(공식 해결 절) | 25 | 47 | 6 |
| Focused(핵심 구간) | 28 | 45 | 6 |
| A(생성 전 최종 차단 우회) | 51 | 12 | 20 |
| B(문단/인접 구간 선택) | 49 | 12 | 20 |

Focused의 3건 복구는 TRAIN_Q270/Q592/Q463이며 불가능 응답 증가는 없었다. 68개 재판정 대상 중 3개 통과. A는 기존 Top5 YES면 그대로, 아니면 Top10을 판정하되 최종 생성 차단을 우회한다. 실제 Judge 판정과 실행 승인 값을 분리 저장했다. B는 동일 Top10을 CrossEncoder로 평가해 최대 5구간/구간당 6,000자/총 12,000자, 인접 1문단을 사용하며 원문 위치 일치를 검증했다.

A는 51/77=66.23%로 B 63.64%, Base 51.95%보다 높은 자동 기술 정답률을 기록했다. Strict 대비 불가능 응답이 14건 증가했으므로 안전성 개선이라 볼 수 없다. A는 Base 대비 정답 17건 획득/6건 손실, 정답 차이 paired bootstrap 95% 구간 [2,20]건. B는 15건 획득/6건 손실, [0,18]건. 고정 자동 채점의 표본 불확실성만 반영한다.

| 구성 | 추론 합계(s) | peak GiB | CORRECT/INCORRECT/UNCERTAIN/거부 (가능 문항) |
|---|---:|---:|---|
| Base | 533.16 | 2.925 | 40/8/14/15 |
| Strict | 283.06 | 3.303 | 25/1/3/48 |
| Focused | 301.05 | 3.303 | 28/1/3/45 |
| A | 638.32 | 3.303 | 51/3/11/12 |
| B | 639.12 | 3.056 | 49/4/12/12 |

B 구간 선택 추가 11.38초. 모델 로딩/기술 Judge 시간 제외. A/B는 생성기 4건, 생성 후 Verifier 17건씩 거부했다. TRAIN_Q535의 z/OS 뷰 오류, Q172의 StoredIQ TLS 지원은 복구 사례. Q037은 다른 인증 절차 혼합, Q006은 다른 CVE 버전 사용에도 자동 승인된 사례다. 원문 일치만으로 적용 조건의 정확성을 보장하지 않는다. 두 전체 실행의 답변·상태·채점 및 선택 구간 동일(시간 제외); 독립 데이터 재현은 아니다.

## 생성 후 Grounding Verifier V0~V4

| 정책 | 동작/관측 결과 |
|---|---|
| V0 | 전체 답변의 근거 일치 판단 |
| V1 | 적용 조건 프롬프트 강화, A 오거부 15.58→44.16% |
| V2 | 주장별 JSON 검증; 최초 241실패(파싱 235/주장 불일치 3/인용 불일치 3), 전체 거부로 실패 |
| V3 | YES/NO/UNCERTAIN 조건부 log-likelihood 점수 |
| V4 | DeBERTa NLI + Qwen Applicability 연속 점수 AND |

V3 36개/V4 432개 초기 조합에서 목표 충족 없음. 관측 점수 재탐색으로 val_106 B+V4(정답 63.64%, 오거부 15.58%, 불가능 응답 65.52%, J 18.90)를 후속 후보로 선정했다. LLM 근거 추출과 3B Generator 역시 세 목표를 동시 충족하지 못했다. B+V4는 기존 test_clean에서 43.75%/20%/70%로 Base(51.25%/6.25%/85%) 대비 정답·오거부 목표 실패. 문단 선택 중 근거 누락, 제품 혼용, 명령어 누락, 검증기 오판이 확인됐다.

## Context Preservation: B/C1/C2/C3

기존 `test_clean` 120건 및 동일 Stage3 Top10을 사용했다. B는 기존 문단 선택, C1은 상위 3개 원본 청크 보존, C2는 B 원본 청크 복원, C3는 기술 식별자 기반 기존 후보 재정렬. 새 검색이 아니라 Generator 입력 구성을 변경했다.

| 구성 | 정답 문서 포함/80 | Reference 전체 문자열 포함/80 | Verifier 미적용 정답률 | 기존 V4 적용 정답률/오거부/불가능 응답 |
|---|---:|---:|---:|---|
| B | 54 | 18 | 51.25% | 43.75/20/70% |
| C1 | 51 | 35 | 58.75% | 50/17.5/65% |
| C2 | 54 | 34 | 51.25% | 46.25/21.25/67.5% |
| C3 | 54 | 35 | 53.75% | 50/16.25/70% |

기존 V4 임계값 NLI .0008610437507741153, Applicability .6176902055740356에서는 모든 구성 목표 미달. 관측 점수 기반 재탐색에서 C1만 34개 목표 충족 조합이 존재했다. 최종 C1의 개발 결과는 정답 46/80, 오거부 5/80, 불가능 응답 29/40, F1 29.31%, J 21.25. 이전 Test를 직접 선택에 사용했으므로 최종 독립 평가가 아니다. 이후 신규 Test 및 배포 모델 변경은 [05_evaluation.md](05_evaluation.md)에서 다룬다.

## 현재 V2 런타임 구성 (동결)

| 구성 요소 | 값 |
|---|---|
| 검색 | Stage3, RRF 융합 및 CrossEncoder 재정렬 Top10 |
| 입력 근거 | Top3 원본 청크 중 빈 항목·중복 제외, 전체 최대 12,000자; 초과 청크 건너뜀 |
| 생성 전 Evidence Judge | 사용하지 않음 |
| Generator | Qwen2.5-1.5B-Instruct + Context QLoRA, NF4, double quantization, FP16 compute |
| 생성 | greedy, max_new_tokens=160 |
| NLI | cross-encoder/nli-deberta-v3-small, batch 8, revision 98f45e15fc3e6c918f51a7e858cda1139cbc9e59 |
| Grounding threshold | 0.0003734179772436619 |
| Applicability YES threshold | 0.29709747433662415 |
| 판정 | 두 점수 모두 유한하고 기준 이상, 거부 시 INSUFFICIENT_INFORMATION |

NLI는 문장 단위 근거 지지 집계이며 Applicability는 적용 조건의 라벨 점수다. 보정된 확률이 아니다. V1 Harness에는 YES>max(NO,UNCERTAIN) 추가 조건이 있다. 오프라인 v3.13 Judge는 서비스 승인 조건이 아니다. `scripts/inference_core.py`는 공통 검색·생성·검증 구성, `scripts/agent/qlora_rag_runtime.py`는 V2 런타임을 담당한다. 실제 독립적인 전문가 검증, 범위 외 질의 안전성, 임계값 일반화는 미검증이다.

## 자료 경로

- 과거 결과: `evaluate_results/106/strict_top5_recheck/run_20261127T233350341282Z/`, `evaluate_results/106/rag_ab/20261129T021317082612Z/`, `.../20261129T030121029173Z/` (`manifest.json`, `cases.json`, `report.json`, `reproduction_check.json`, `review_notes.json`).
- C1 개발: `evaluate_results/120/final_rag_b_v4/`, `evaluate_results/120/context_preservation/`, `evaluate_results/120/final_c1_adapters/`.
- 11월 28일 재판정 테스트 73/74 통과·1 skip, 11월 29일 A/B 75/76 통과·1 skip. 역사적 파일은 현재 소스 트리에서 정리된 경우가 있으므로 복구 안내 참조.

원본: `RAG_개선1~3.txt`, `Strict_RAG_과도한_거부_개선_실험기록.txt`, `final_rag.txt`, `final_eval.txt`, `RAG_최종_개선_실험_및_선정_기록.txt`, `RAG_C1_개선_및_최종_모델_비교.txt`, 두 `PATCH_NOTES`, `rag_optimization_review.md`, `과정.txt`, `평가1.txt`. 현재 런타임 정보는 9~10단계 구현·검증 기록 보완.
