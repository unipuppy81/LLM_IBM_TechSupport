# 01. 데이터 및 검색 시스템

## 데이터 품질과 평가 설계

문자열 정규화, 필수 필드 검사, 중복 검사, 동일 질문 그룹화를 적용해 train/validation/test의 중복 유입을 줄였다. 초기 `train.json`, `val.json`, `test.json`을 clean 버전으로 정리했다. `val_clean.json` 135건(가능 90, 불가능 45)을 직접 검토해 29건(가능 13, 불가능 16)을 제외하고 `val_106.json` 106건(77/29)을 개발 세트로 고정했다. 별도 최종 데이터의 사용 범위는 [05_evaluation.md](05_evaluation.md)를 참고한다.

## 검색 아키텍처

BM25는 제품명·버전·오류 코드 등 정확한 기술 문자열, Dense는 의미적 유사성을 활용한다. RRF로 두 검색 결과를 융합하고 CrossEncoder로 후보를 재정렬한다. FAISS는 벡터 인덱스를 검색한다. Hit@K는 답변 가능 문항 중 정답 원본 문서가 상위 K에 있는 비율이다. MRR@10은 첫 정답 문서의 역순위 평균, nDCG@5는 상위 순위의 관련성을 고려한 지표다. 문서 적중은 실제 정답 문장이 포함됐다는 보장이 아니다.

### 초기 비교 (val_clean, 답변 가능 90건)

| 검색 방식 | Hit@5 | MRR@10 | 전체 시간(s) |
|---|---:|---:|---:|
| BM25 | 53.33% | .4318 | 2.831 |
| Dense | 50.00% | .4042 | 9.623 |
| Hybrid | 55.56% | .4419 | 7.695 |
| Hybrid+Reranker | 54.44% | .4632 | 39.928 |

## 검색 최적화

| 실험 | 초기 선정 결과 |
|---|---|
| BM25 k1/b, 토큰 분할, stopword, 알고리즘 | Robertson 기반 비교 결과 채택 |
| Chunking | 문자 1,250자, overlap 150자 |
| Embedding | BAAI/bge-small-en-v1.5 |
| 차원 | PCA 384→192 (256·128도 비교) |
| FAISS | HNSW M=32, efSearch=128 |
| 초기 Hybrid | BM25/Dense 가중치 0.5/1.0, RRF K=10 |
| 중복 | 동일 원본 문서당 청크 1개(초기 실험 설정) |
| 초기 Reranker | cross-encoder/ms-marco-MiniLM-L6-v2, 후보 10, Top5, batch 8, max_length 512 |

초기 설정은 최종 Stage3의 모든 설정과 동일하지 않다. Stage3에서는 후보 확대·순위 결합·prior를 다시 비교했다. 정확한 실행 설정은 해당 실험 manifest와 유지된 소스를 기준으로 한다.

### FAISS 비교

| 인덱스 | FlatIP 기준 Recall@50 | 평균 검색 ms | MiB | Reranker Hit@5 |
|---|---:|---:|---:|---:|
| FlatIP | 100% | 3.187 | 81.32 | 63.33% |
| IVFFlat nprobe=8 | 78.04% | .122 | 82.35 | 54.44% |
| IVFFlat nprobe=32 | 92.40% | .465 | 82.35 | 61.11% |
| HNSW efSearch=64 | 95.00% | .101 | 110.14 | 63.33% |
| HNSW efSearch=128 | 98.11% | .190 | 110.14 | 63.33% |

HNSW 128은 FlatIP 대비 검색 부분 약 16.8배 빠르며 적중률을 유지했다. 인덱스는 약 35% 더 크고, 이 속도 비율은 전체 LLM 응답 시간의 개선 배수가 아니다. 최신 로컬 서비스 로그는 111,023개 벡터, 192차원, PCA, HNSW M=32/efSearch=128, FAISS CPU threads=4를 확인했다.

### Reranker 모델 비교

| 모델 | Hit@5 | MRR@10 | nDCG@5 | ms/질문 | peak GiB |
|---|---:|---:|---:|---:|---:|
| MiniLM-L6-v2 | 66.67% | .5231 | .5537 | 31.19 | .227 |
| MiniLM-L4-v2 | 65.56% | .5050 | .5351 | 20.06 | .214 |
| MiniLM-L12-v2 | 60.00% | .4293 | .4598 | 62.51 | .267 |
| BGE Reranker Base | 60.00% | .4838 | .4999 | 160.01 | 1.307 |

L6을 품질 우선으로 유지했다. batch 8/16/32/64는 동일 순위 품질을 기록했고 batch 8은 29.841ms/질문, .160 GiB로 선정됐다. 초기 최적화의 Hybrid Hit@5 61.11% → Reranker 66.67%, MRR .5067→.5231, nDCG .5225→.5537, 10.777→12.069초. 초기 Reranker 대비 적중률 54.44→66.67%(49→60건).

## Stage2 및 Stage3 (val_106, 답변 가능 77건)

Stage2는 제품/버전/CVE/APAR/오류 코드 Soft filter(강도 1.0), 후보 수 10/20/30/50을 비교해 10개를 유지했고 Query Rewrite를 채택하지 않았다. Stage3는 Stage2 Hit@5 실패 11건을 분석한 뒤 검색 후보 확대, RRF 가중치/K, 192·384차원, 문서 단위 RRF, Reranker ensemble 및 retrieval prior를 검토했다. 5-Fold held-out 평가도 수행했다. 개발 세트 내 검증이며 외부 일반화 검증은 아니다.

| 지표 | 기존 Reranker | Stage2 | Stage3 |
|---|---:|---:|---:|
| Hit@1 | 53.25% | 58.44% | 63.64% |
| Hit@5 | 84.42% | 85.71% | 89.61% |
| Hit@10 | 89.61% | 90.91% | 90.91% |
| MRR@10 | .6603 | .6994 | .7378 |
| nDCG@5 | .6935 | .7236 | .7703 |

최종 C1은 Stage3 Top10을 입력 후보로 사용한다. 실제 런타임의 Top3 보존 및 승인 정책은 [02_rag.md](02_rag.md)를 참고한다. 검색 적중 개선에도 생성 전 거부와 근거 누락이 남아 RAG 검증 구조를 변경했다.

## 근거 및 보존

원본: `retrieval_experiments.txt`, `RAG_개선1.txt`, `RAG_개선2.txt`, `RAG_개선3.txt`, `rag_optimization_review.md`, `과정.txt`. 원본 세부 파라미터 탐색 로그와 135문항별 분석은 원본 아카이브에 보존. 추가 확인: 12월 1일 사용자 CUDA 서비스 로그.
