# IBM TechSupport Agent / Harness

Agent는 Base + RAG C1을 첫 시도로 사용한다. Python 정책이 검색, 질의 재작성, 생성, 검증 도구를 호출한다. 도구 선택 조건과 실행 횟수는 코드로 고정했다.

| 단계 | 동작 |
| --- | --- |
| 첫 검색 | Stage3 Top10의 순위를 유지하고 상위 3개 원본 청크를 C1 방식으로 선택한다. |
| 생성·검증 | 어댑터를 적용하지 않은 Qwen2.5-1.5B로 답변을 생성한다. C1의 Applicability 및 NLI 임계값을 적용한다. Agent는 Applicability의 YES 점수가 NO와 UNCERTAIN보다 높을 때 답변을 승인한다. |
| 재검색 | 근거 부족, 생성기 거부 또는 검증 실패 시 한 번 더 검색한다. 재작성이 제품·버전·오류 코드 등 감지된 신호를 보존하고 검색어를 바꾸면 Stage3를 호출한다. 그 외에는 원래 질의로 Hybrid를 호출한다. |
| 종료 | 재검색 후보에도 원래 질문과 동일한 검증 기준을 적용한다. 입력 근거가 첫 시도와 같으면 생성기를 다시 호출하지 않는다. 통과한 후보가 없으면 `INSUFFICIENT_INFORMATION`을 반환한다. |

응답 JSON에는 결과, 사용 청크 ID와 파일명, 전략별 검색 질의, 검증 점수, 도구 실행 시간이 포함된다. 사용 청크는 생성기에 전달한 근거다.

## 실행

저장소 루트에서 Windows PowerShell로 실행한다. 라이브 실행에는 CUDA, 프로젝트 Python 의존성, 로컬 Qwen·임베딩 모델, 청크 및 FAISS/BM25 인덱스, 로컬 Hugging Face 캐시의 reranker와 고정 리비전 NLI 모델이 필요하다.

```powershell
$env:PYTHONPATH = (Resolve-Path .\IBMTechSupport\scripts).Path
$python = '.\IBMTechSupport\.venv\Scripts\python.exe'
& $python -m agent "How do I diagnose SQLCODE -911 in Db2?"
& $python -m agent --baseline "How do I diagnose SQLCODE -911 in Db2?"
& $python -m evaluate.evaluate_agent --output IBMTechSupport/evaluate_results/agent/val_106.json
```

라이브 비교는 C1과 Agent에 동일한 첫 시도를 사용한다. 기본 데이터셋은 기존 개발 세트인 `val_106.json`이다. `--dataset`으로 동일 스키마의 별도 데이터셋을 지정할 수 있다. `--limit`은 소량 실행 확인에 사용한다. 비교값은 자동 기술 Judge의 정답률, Token F1, 오거부율, 불가능 응답률, 재검색 경로별 빈도, 재검색 답변 승인·정답 건수, p50/p95 지연시간이다. 지연시간은 모델 로딩과 사후 평가를 제외한 질문 처리 시간이다.

## 저장된 C1 로그 재생

```powershell
& $python -m evaluate.evaluate_agent --replay-c1
& $python -m unittest agent.test_harness
```

| test_clean 120건 | C1 로그 재현 | Agent 첫 시도 정책 |
| --- | ---: | ---: |
| 기술 정답 | 46/80 | 46/80 |
| 오거부 | 5/80 | 7/80 |
| 불가능 응답 | 29/40 | 28/40 |
| Token F1 | 29.31% | 28.62% |

Agent 정책에서 19건이 재검색 조건에 해당한다. 위 수치는 저장된 후보와 검증 점수를 재사용한 값이다. 원래 C1 설정 선정에도 쓰인 데이터이며, 재검색 효과와 전체 Agent 성능은 라이브 비교에서 측정한다.
