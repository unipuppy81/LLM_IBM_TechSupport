# 04. LoRA/QLoRA 학습 및 개선

## 구현 및 초기 실패

SFT는 질문/정답(또는 거부 마커)/선택 근거를 chat template으로 변환하고 label masking을 통해 응답 학습 손실을 계산한다. LoRA는 base 가중치를 동결하고 저랭크 Adapter만 학습한다. QLoRA는 base를 4-bit NF4로 양자화하고 double quantization/FP16 compute로 Adapter를 학습한다. 초기 공통 r=8, alpha=16, dropout=.05, q_proj/v_proj, gradient checkpointing을 사용했다.

| 초기 val_106 | Base | LoRA | QLoRA |
|---|---:|---:|---:|
| 기술 정답률 | 50.65% | 0% | 0% |
| 오거부 | 9.09% | 100% | 100% |
| 불가능 응답 | 72.41% | 0% | 0% |
| peak GPU GiB | — | 3.642 | 2.745 |
| 학습 시간(s) | — | 371 | 464 |

두 Adapter는 모든 답변을 거부했다. QLoRA 메모리 감소 약 24.6%, 시간 증가 약 25.1%. 자원 개선이 답변 품질 개선을 뜻하지 않는다.

## 데이터·학습 구조 개선

Stage0: 학습 634건 중 Validation ID 중복 83건 제거, 551건 기준선. Stage1: 완전 중복 2, 정규화 중복 초과 17, 라벨 충돌 10, 다른 정답 6그룹을 진단했다. Chat Template/label masking/EOS는 정상, 질문 절단 42건·정답 절단 57건. 중복·충돌 12건 제거 후 539건, 정답 품질/형식 4건 수정에도 F1 0%. Stage2: 생성 우선 프롬프트 실패, max_length 512→2048 및 상세 프롬프트에서 F1 .77%로 제한적 개선. 불가능 답변 평균 4토큰 vs 가능 75.13토큰을 보고 Loss Weighting을 시험했다.

| 불가능 샘플 Loss weight | F1 | 정답률 | 오거부 | 불가능 응답 | J |
|---|---:|---:|---:|---:|---:|
| 1.0 | .77% | 1.30% | 97.40% | 3.45% | -.85 |
| .5 | 1.77% | 5.19% | 92.21% | 6.90% | .89 |
| .25 | 3.07% | 9.09% | 83.12% | 6.90% | 9.98 |
| .175 | 7.03% | 16.88% | 63.64% | 24.14% | 12.22 |
| .1 | 약 14% | 33.77% | 29.87% | 72.41% | -2.28 |
| .05 | 18.49% | 41.56% | 3.90% | 100% | -3.90 |

.175가 해당 실험의 J 기준 선정값이다. 짧은 거부문 학습의 영향은 가설이며 인과를 확정하지 않는다.

## 학습 설정 및 데이터 구성 실험

Stage3: LR 1e-4/2e-4/5e-4, Epoch 1/2/3, grad accumulation 4/8/16, inference prompt를 비교해 2e-4/2/8/상세 프롬프트 유지. 동일 상세 프롬프트 Base F1 25%, 정답 62.34%, 오거부 0%, 불가능 응답 100%; LoRA F1 7.03%, 정답 16.88%, 오거부 63.64%, 불가능 응답 24.14%였다.

| Stage4 구조 | trainable parameters | F1 |
|---|---:|---:|
| q_proj,v_proj | 1,089,536 | 7.03% |
| q,k,v,o_proj | 2,179,072 | .78% |
| all-linear | 9,232,384 | 2.02% |

Rank/alpha 8/16, 16/32, 32/64에서 F1 7.03/.35/.69%; 기존 구조 유지. 파라미터 확대가 개선을 보장하지 않았다.

| 학습 구성 | F1 | 기술 정답 | 오거부 | 불가능 응답 |
|---|---:|---:|---:|---:|
| 539건 (172 불가능 포함) | 7.03% | 16.88% | 63.64% | 24.14% |
| 가능 367건 | 21.70% | 58.44% | 0% | 100% |
| QA 증강 532건 | 21.50% | 53.25% | 0% | 100% |
| Oracle Base | 37.66% | 84.42% | 2.60% | 55.17% |
| Oracle LoRA | 45.08% | 63.64% | 0% | 0% |
| RAG Base | 29.28% | 59.74% | 15.58% | 93.10% |
| RAG LoRA | 33.43% | 55.84% | 0% | 93.10% |

Oracle은 정답 근거 직접 제공, 불가능 질문에는 빈 근거를 제공했으므로 실제 검색·거부 성능으로 해석하지 않는다. 이후 생성 프롬프트 변경 실험 20.12→17.36% F1로 기존 상세 프롬프트 유지. 154개 생성 답변 검토에서 기술 불일치·필수 정보 누락·질문 의도 불일치·근거 미확인 주장 발견.

Train Clean Ver2: 532건 중 정답 8건 수정, 23건 보완, 근거 부족 8건 제외, 24건 추가 → 548건. F1 21.59%로 개선됐으나 동일 상세 프롬프트 Base 25% 미달.

## DPO와 DAPT

| 실험 | 설정 | F1(val_106) |
|---|---|---:|
| SFT | 정제 548 QA | 21.59% |
| DPO Test1 | 76 preference pairs, LR 5e-6, 1 epoch | 21.53% |
| DPO Test2 A | 2e-5, 1 epoch | 21.69% |
| DPO Test2 B | 5e-6, 3 epoch | 21.76% |
| DAPT 1 epoch + SFT | IBM 문서 310개, CLM 후 SFT | 23.71% |
| DAPT 3 epoch + SFT | 후보 A: q_proj/v_proj r8 | 22.42% |

DAPT 후보 B(all-linear r32)는 부분 실행으로 최종 비교 불가. SFT vs DAPT+SFT의 Train F1 19.36/19.50%, Validation F1 21.59/23.71%, Train EM 모두 0%. 학습 데이터 정답과 반대 기술 사실 생성 사례가 있어 단순 과적합만으로 설명하기 어렵다. 데이터 정합성·학습 목표의 한계가 남는다. DPO/DAPT 모두 Base 우위 입증 실패, 최종 구성 제외.

## 동결 Adapter 및 현재 학습 인터페이스

| 항목 | 값 |
|---|---|
| Closed-book 입력 | 548개 답변 가능 QA |
| Context 입력 | 539개 QA(172개 불가능 포함), 근거 포함 |
| Validation | 106개, 불가능 29 |
| 공통 | epoch 2, max_length 2048, grad_accum 8, lr 2e-4, seed 42 |
| Context loss | 불가능 가중치 .175 |
| 배포 Adapter | `models/finetuning/final_lora_qlora/matched_v1/context/qlora` |

동일 학습 조건의 4종 Adapter를 유지하며 C1 실험에서 재학습하지 않았다. 기존 `test_clean` 기준 학습 peak GiB: closed LoRA 4.869 / QLoRA 4.024, context LoRA 6.565 / QLoRA 5.801. 최종 선택 근거는 05 문서.

10-5에서 `scripts/finetuning/train_models.py`로 학습 실행 진입점을 통합했다. 기존 학습 루프의 완전한 재작성이나 모든 원본 Trainer 제거는 아니다. 기본 실행은 데이터/4종 Adapter 무결성 확인이며 실제 학습은 수행하지 않는다.

```powershell
python IBMTechSupport/scripts/finetuning/train_models.py self-test
python IBMTechSupport/scripts/finetuning/train_models.py
python IBMTechSupport/scripts/finetuning/train_models.py train --method qlora --kind context --run-name example
```

마지막은 실행 계획 확인용이다. 실제 새 학습은 `--execute` 명시 필요; 새 run-name으로 기존 결과 덮어쓰기 방지. 기존 4종 Adapter와 훈련/검증 입력 SHA 검증 통과, 단위 8/8. 정리 후 동일 무결성 재검증 통과. 실제 GPU 재학습은 미수행. 오류 발생 시 원본 학습/실험 파일을 Git archive에서 복구할 수 있다.

원본: `LoRA_QLoRA_개선1.txt`, `평가1.txt`, `과정.txt`. 보완: 10-5/10-7 사용자 실행 로그. 모든 탐색값과 QA별 분석은 원본 아카이브에 보존.
