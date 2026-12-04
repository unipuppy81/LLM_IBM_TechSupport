# Integrated Evaluation

- Model: `qwen2.5:1.5b-instruct-q4_K_M`
- Machine: `COM2`
- Status: **passed**

| Benchmark | Score | Samples | Status | Wall time (s) |
|---|---:|---:|---|---:|
| mmlu_pro | 15.71% | 70 | passed | 180.344 |
| humaneval | 40.00% | 20 | passed | 62.688 |

- 원본 결과 경로와 실행 전후 모델 메타데이터는 manifest.json 참조.
- 벽시계 시간에는 데이터 로딩 및 Docker 채점 등이 포함되며 순수 추론 시간이 아니다.
- GPU 정보는 실행 전후 스냅샷이며 최대 사용량이나 연속 측정값이 아니다.
- Digest 일치는 실행 전후 태그 조회 결과이며 모든 개별 요청의 불변성을 보장하지 않는다.
