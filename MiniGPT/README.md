# MiniGPT

문자 단위의 작은 GPT를 PyTorch로 직접 구현한 프로젝트다. Transformer의 각 연산이 **다음 토큰 예측 → 손실 계산 → 가중치 업데이트 → 텍스트 생성**으로 어떻게 이어지는지 확인하는 것이 목표다. IBMTechSupport의 Qwen 기반 서비스와는 별도의 학습 프로젝트다.

## 전체 흐름

```mermaid
flowchart TD
    A["원본 텍스트"] --> B["정제 및 Train/Validation/Test 분할"]
    B --> C["Train에서 문자 어휘 생성"]
    C --> D["토큰화 및 64자 입력·정답 구성"]
    D --> E["GPT: Embedding → Transformer → Logits"]
    E --> F["Cross-Entropy Loss → AdamW 학습"]
    F --> G["체크포인트 저장"]
    G --> H["Validation/Test 평가"]
    G --> I["프롬프트 입력 후 다음 문자 반복 생성"]
    B --> H
```

Train은 한 칸 뒤의 문자를 예측하도록 모델을 학습한다. 저장된 체크포인트는 평가와 텍스트 생성에 공통으로 사용한다.

## 무엇을 구현했나

입력 문자를 정수 토큰으로 바꾸고, Token Embedding과 학습 가능한 Position Embedding을 더한다. 각 Transformer Block은 미래 문자를 볼 수 없도록 가린 Multi-Head Self-Attention과 Feed-Forward Network로 구성했다. 두 연산 앞에는 LayerNorm을, 뒤에는 Residual Connection을 적용했다. 마지막에는 LayerNorm과 출력층을 거쳐 다음 문자별 Logits를 계산한다.

학습에서는 길이 64의 입력에 대해 한 칸 뒤 문자를 정답으로 삼아 Cross-Entropy Loss를 계산하고 AdamW로 가중치를 갱신한다. 생성은 직전 출력 문자를 다시 입력하는 방식이며 Greedy와 Temperature·Top-k·Top-p Sampling을 구현했다.

| 설정 | 현재 값 |
|---|---:|
| Tokenizer | 문자 단위, 학습 데이터에서 어휘 생성 |
| Embedding / Attention | 16차원 / 4 heads |
| Transformer Blocks | 2개 |
| 최대 문맥 / Batch | 64자 / 32개 |
| 학습 | 1,000 steps, AdamW, learning rate 3e-4 |

## 데이터와 검증

원본 텍스트는 순서를 유지한 채 Train 90%, Validation 5%, Test 5%로 분리한다. 어휘는 Train에서만 만들고, 다른 분할에 어휘 밖 문자가 없는지 검사한다. 학습 중 Loss를 기록하며 Validation/Test에서 **Loss, Perplexity, 다음 문자 Accuracy**를 출력한다. 저장한 모델을 새 객체로 다시 불러온 뒤 가중치와 같은 입력에 대한 Logits가 일치하는지도 확인한다.

각 구성요소는 Embedding, Attention, Block, 역전파, Optimizer 순서로 따로 실행하며 출력 모양과 Gradient 등의 기본 동작을 검사할 수 있다. 이는 학습된 모델의 언어 품질을 증명하는 평가와는 구분한다.

## 범위

작은 문자 단위 Decoder-only 모델로, Transformer 학습 흐름을 구현하고 확인하는 데 초점을 맞췄다. 지시문 학습이나 대화형 서비스는 포함하지 않는다. 모델 품질을 주장할 고정 평가 결과는 README에 기재하지 않았다.
