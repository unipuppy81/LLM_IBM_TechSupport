# LLM Projects

LLM의 기본 모델 구조를 직접 구현하는 단계와, 기존 언어 모델을 이용해 문서 기반 질의응답 서비스를 만드는 단계를 담은 저장소다.

| 프로젝트 | 내용 | 문서 |
|---|---|---|
| MiniGPT | 문자 단위 GPT의 Tokenizer, Causal Attention, 학습·평가·생성 구현 | [MiniGPT README](MiniGPT/README.md) |
| IBMTechSupport | IBM 기술 문서 검색, Qwen 기반 답변 생성·검증, Agent/Harness, 로컬 Serving·Docker UI | [IBMTechSupport README](IBMTechSupport/README.md) |

## 구성

`MiniGPT/`는 작은 Decoder-only GPT를 PyTorch로 조립해 다음 문자 예측 과정을 확인한다.  
`IBMTechSupport/`는 사전 학습된 Qwen2.5-1.5B-Instruct를 사용하며,  
데이터 정리부터 검색·RAG·Fine-tuning·Agent/Harness·Serving/Deployment 까지 개발 실험과 현재 서비스를 기록했다.

프로젝트별 실행 순서, 평가 기준, 결과와 한계는 각 README에 정리했다.  
IBMTechSupport의 상세 문서 5개는 `IBMTechSupport/docs/readme/`에 둔다.
