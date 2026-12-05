# 검색 성능 평가 및 학습 데이터 구축

## 1. 검색 환경 및 기준 구성

| 항목 | 설정 |
|---|---|
| 실행 환경 | MacBook Air M2, 통합 메모리 8GB, Python 3.12 (`.venvmac`) |
| Sparse Retrieval | BM25 (ATIRE, k1=1.5, b=0.25) |
| Embedding Model | `BAAI/bge-small-en-v1.5` |
| Dense Retrieval | FAISS HNSW, PCA 192차원 |
| HNSW | M=32, efConstruction=80, efSearch=128 |
| Hybrid | BM25 + Dense + Weighted RRF |
| RRF 설정 | k=10, BM25 weight=0.5, Dense weight=1.0 |
| 후보 및 재정렬 | 검색 후보 50개, Reranker 입력 10개, 최종 5개 (일반 Hybrid 기준) |
| CrossEncoder | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| 기존 서비스 | Qwen2.5-1.5B-Instruct + Context QLoRA, NLI + Applicability |

일반 Hybrid 기준과 기존 서비스의 Stage3 검색 정책은 별도 평가했다. 서비스 정책을 일반 Hybrid와 동일한 설정으로 간주하지 않는다.

## 2. Corpus 및 검색 인덱스

원본 `data/raw/corpus.zip`을 기존 청킹 방식으로 재구축했다.

| 항목 | 결과 |
|---|---:|
| 원본 문서 | 28,481 |
| 생성된 청크 | 111,023 |
| Chunk Size | 1,250자 |
| Overlap | 150자 |
| 평균 청크 길이 | 1,054.15자 |
| Dense PCA 임베딩 Shape | (111023, 192) |

청크는 `chunk_id`, `document_id`, `filename`, `source_path`, `chunk_index`, `start_char`, `end_char`, `text`를 포함한다. BM25 및 HNSW 인덱스를 준비했고, 기존 PCA 임베딩의 일치 여부는 32개 청크 표본으로 확인했다. 전체 임베딩의 원문 대응을 전수 확인한 것은 아니다.

주요 산출물: `datasets/corpus_chunks.jsonl`, `datasets/bm25_index/`, FAISS HNSW 인덱스.

Mac 환경에서는 PyTorch를 FAISS보다 먼저 로딩한다. CrossEncoder는 CPU에서 NaN이 발생하여 MPS로 실행했다.

## 3. 검색 Baseline 평가

Validation 106개 중 답변 가능 질문 77개를 대상으로 문서 단위 검색 성능을 측정했다. 결과는 비율(0~1)이다.

| 검색 방식 | Hit@1 | Hit@5 | Recall@5 | MRR@5 | NDCG@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6234 | 0.7273 | 0.7208 | 0.6677 | 0.6779 |
| Dense | 0.5065 | 0.7403 | 0.7273 | 0.5957 | 0.6246 |
| Hybrid | 0.5714 | 0.7792 | 0.7662 | 0.6509 | 0.6755 |
| Reranker | 0.5325 | 0.8442 | 0.8312 | 0.6532 | 0.6935 |
| 기존 서비스 Stage3 (V0) | 0.5844 | 0.8831 | 0.8701 | 0.6920 | 0.7317 |

기본 검색 평가의 MRR@10은 BM25 0.6793, Dense 0.6039, Hybrid 0.6662, Reranker 0.6603이다. MRR@5와 MRR@10은 직접 비교하지 않는다.

- Hit@K: 상위 K개에 정답 문서가 하나 이상 포함된 질문 비율
- Recall@K: 알려진 정답 문서 중 상위 K개에서 검색된 비율의 질문별 평균
- MRR@K: 상위 K개 내 첫 정답 순위의 역수 평균
- NDCG@K: 정답 관련성과 순위를 함께 반영하는 정규화 지표

V0는 Hit@5, Recall@5, MRR@5, NDCG@5에서 가장 높았고, Hit@1은 BM25가 가장 높았다. 이는 검색 기준선 결과이며 RAG 답변 정확도나 Fine-tuning 개선 효과를 의미하지 않는다.

결과 파일: `results/baseline.json`, `results/service_baseline.json`.

## 4. Positive 학습 데이터 구축

### 4.1 원본 QA

| 구분 | Train | Validation |
|---|---:|---:|
| 전체 질문 | 632 | 106 |
| 답변 가능 | 422 | 77 |
| 답변 불가능 | 210 | 29 |

입력 파일: `IBMTechSupport/data/processed/train_clean.json`, `val_106.json`.

원본 QA의 질문, 정답, 참조 문서를 사용해 실제 정답을 뒷받침하는 청크를 찾는다. 질문 ID의 `TRAIN_Q` / `DEV_Q` 접두사는 원본 식별자이며 현재 분할을 뜻하지 않는다.

### 4.2 정답 근거 매핑

1. Single-Chunk Mapping: 참조 문서 내부에서 정규화된 정답 문자열을 포함하는 청크를 찾는다.
2. Multi-Chunk Mapping: 한 청크에 정답이 모두 포함되지 않으면 연속 청크의 위치 및 원문을 이용해 근거를 구성한다.
3. Semantic Review: 문자열 일치만으로 판정할 수 없는 문항은 질문과 정답, 근거 문장을 함께 검토한다.
4. Merge: Single / Multi / Partial / Unanswerable 상태를 기록하고, 검증된 단일 근거만 단일 Positive 학습 쌍에 포함한다.

| 매핑 결과 (정제 전) | Train | Validation |
|---|---:|---:|
| 초기 문자열 일치 질문 | 373 | 45 |
| 초기 검토 대상 질문 | 49 | 32 |
| 최종 Single-Chunk 질문 | 378 | 50 |
| Single Positive 쌍 | 386 | 51 |
| Multi-Chunk 질문 | 43 | 24 |
| Multi-Chunk 근거 그룹 | 43 | 26 |
| Partial (불완전 근거) | 1 | 3 |
| Unanswerable | 210 | 29 |
| Single + Multi 근거 확보 | 421/422 | 74/77 |

근거 확보율은 Train 99.76%, Validation 96.10%이다. 이는 검토 기준으로 확보한 근거의 비율이며 검색 모델 정확도가 아니다. Multi-Chunk는 독립적인 단일 Positive로 간주하지 않고 근거 그룹으로 보존한다. Semantic Review는 LLM 기반으로 수행했으며 독립 전문가 검증은 아니다.

## 5. Random Negative Sampling

정답 문서 및 동일 Positive 원문을 제외한 코퍼스에서 무작위 Negative를 선택한다. 동일 질문 내부에서 중복 Negative를 방지한다.

- Random Seed: 42
- Positive 쌍당 Negative: 3개
- Triplet: `(anchor, positive, negative)`
- Anchor: 질문 / Positive: 정답 근거 청크 / Negative: 비관련 청크

| 생성 결과 (정제 전) | Train | Validation |
|---|---:|---:|
| Positive 쌍 | 386 | 51 |
| Random Triplets | 1,158 | 153 |
| 표본 검토 | 20 | 20 |
| 표본에서 발견된 False Negative | 0 | 0 |

표본 검토 결과만으로 전체 Negative의 의미적 적합성을 보장할 수 없다.

## 6. Data Leakage 검사 및 데이터 정제

### 6.1 검사 방법

질문 ID, 완전 중복, 정규화 중복, 유사 질문, 참조 파일명, 문서 ID, 근거 청크, Positive 청크와 Train Negative–Validation 근거 중복을 검사했다.

유사 질문은 Character 3-gram Cosine Similarity ≥ 0.85 또는 Word Jaccard Similarity ≥ 0.80으로 선별했다. 초기 Train/Validation 비교 대상은 632 × 106 = 66,992개 질문 쌍이다.

### 6.2 정제 정책

- Validation 참조 문서를 공유하는 Train 질문 8개를 제외했다. 엄격한 참조 문서 분리를 위해 선택한 정책이다. 고정 코퍼스 검색에서 동일 문서 참조 자체가 반드시 데이터 누출은 아니다.
- Train 내부 정규화 중복 21개 그룹(42개 레코드)은 정답·답변 가능 여부·참조 정보의 비교값이 충돌하여 모두 보류/제외했다. 16개 완전 중복 그룹은 이 21개 그룹에 포함된다.
- 유사 질문 8쌍은 CVE가 달라 유지했다. 
- Validation 참조 문서 및 동일 원문을 포함하는 Train Negative를 제외하고, 영향받은 12개 질문의 39개 Triplet을 재추출했다.
- Validation과 전체 검색 코퍼스는 유지하고 정제본을 `datasets/clean/`에 별도로 저장했다.

### 6.3 정제 결과

| 검사 항목 | 정제 전 | 정제 후 |
|---|---:|---:|
| Train/Val 질문 ID 중복 | 0 | 0 |
| Train/Val 완전 중복 | 0 | 0 |
| Train/Val 정규화 중복 | 0 | 0 |
| 참조 파일명 중복 | 6 | 0 |
| 참조 문서 ID 중복 | 6 | 0 |
| 승인 근거 청크 중복 | 3 | 0 |
| Single Positive 청크 중복 | 2 | 0 |
| Train Negative/Val Evidence 중복 | 1 | 0 |
| Train 내부 완전 중복 | 16 | 0 |
| Train 내부 정규화 중복 | 21 | 0 |
| Val 내부 완전/정규화 중복 | 0 | 0 |
| 유사 질문 쌍 | 8 | 8 |

| 데이터 규모 | 정제 전 Train | 정제 후 Train | Validation (유지) |
|---|---:|---:|---:|
| 전체 질문 | 632 | 582 | 106 |
| Single-Chunk 질문 | 378 | 341 | 50 |
| Multi-Chunk 질문 | 43 | 40 | 24 |
| Partial | 1 | 0 | 3 |
| Unanswerable | 210 | 201 | 29 |
| Positive 쌍 | 386 | 349 | 51 |
| Random Triplets | 1,158 | 1,047 | 153 |

Train 제외 문항은 총 50개(8개 공유 참조 + 42개 레이블 충돌)이다. 제외 문항 전체가 잘못된 레이블이라는 뜻은 아니다. 원본과 검사 보고서는 보존했다.

재추출된 39개 Negative는 LLM 기반 의미 검토에서 모두 True Negative로 분류됐다. 결과는 `train_resampled_negative_reviewed.jsonl`에 기록했다. 이는 별도의 검토 산출물이며 정제 Triplet의 레이블을 자동 갱신한 것으로 간주하지 않는다.

결과 파일: `results/data_leakage_audit.json`, `results/data_leakage_clean_audit.json`.

## 7. 스크립트 구성

| 파일 | 기능 |
|---|---|
| `evaluate_baseline.py` | BM25 인덱스 구축, 기본 검색 및 서비스 검색 평가 |
| `build_dataset.py` | Single-Chunk 매핑, 검토 데이터 생성, Multi-Chunk 매핑, Positive 통합 |
| `negative_sampling.py` | Random Negative Sampling 및 검토 표본 생성 |
| `data_validation.py` | 데이터 중복·누출 검사 및 정제 |

네 파일의 CLI 인식을 확인했다. 통합 이후 전체 기능 재실행은 확인하지 않았다.

## 8. 데이터 및 평가의 한계

- `TRAIN_Q049`: 질문 제목(CVE-2017-1731), 본문(CVE-2017-1741), 질문의 WAS V8.5 및 정답의 Fix Pack 8.0.0.15 사이에 불일치 가능성이 있다. 위 정제 통계에는 해당 문항의 추가 제외가 반영되지 않았다.
- Negative 검토는 표본 및 재추출 대상에 대한 LLM 기반 판정이며, 전체 학습 데이터의 관련성을 전수 검증한 결과는 아니다.
- Validation은 과거 검색 설정 선정에도 사용된 데이터이며 독립적인 최종 테스트 세트가 아니다.
