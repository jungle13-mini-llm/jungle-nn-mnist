# REPORT - NumPy 신경망으로 손글씨 숫자 인식

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 301 | 4팀 | 이예준, 강민구, 권창현 | 핵심 함수는 각자 구현 → 코어타임 리뷰 → 테스트 통과분만 main 병합 |

## 1. 전체 학습 흐름

MNIST baseline 기준 (B 128, H 128, SGD lr 0.1, 10 epoch). epoch마다 469번 반복하고, 마지막 batch만 96장이다.

```mermaid
flowchart LR
  X["입력 x<br/>(128, 784)"]
  A1["Affine 1<br/>(128, 128)<br/>📌 self.x"]
  R["ReLU<br/>(128, 128)<br/>📌 mask"]
  A2["Affine 2<br/>(128, 10)<br/>📌 self.x"]
  SM["Softmax + CE<br/>p (128, 10)<br/>📌 y_prob, y_true"]
  L(("loss L<br/>scalar"))
  P1[("W1 · b1<br/>784×128 + 128")]
  P2[("W2 · b2<br/>128×10 + 10")]
  OPT["🔵 SGD.update<br/>params −= lr × grads"]

  X --> A1 --> R --> A2 --> SM --> L
  L -.->|시작| SM
  SM -.->|dlogits| A2
  A2 -.->|da| R
  R -.->|dh| A1
  A1 -.->|"dx (안 씀)"| X
  P1 -.- A1
  P2 -.- A2
  OPT ==> P1
  OPT ==> P2

  linkStyle 0,1,2,3,4 stroke:#d6127e,stroke-width:3px
  linkStyle 5,6,7,8,9 stroke:#a8551b,stroke-width:2.5px
  linkStyle 10,11 stroke:#13242e,stroke-width:1.5px,stroke-dasharray:4 3
  linkStyle 12,13 stroke:#1f7aa0,stroke-width:3px
  classDef lay fill:#ffffff,stroke:#13242e,stroke-width:1.5px,color:#13242e
  classDef param fill:#fbfbf2,stroke:#13242e,stroke-dasharray:4 3,color:#13242e
  classDef upd fill:#ffffff,stroke:#1f7aa0,stroke-width:2.5px,color:#13242e
  class X,A1,R,A2,SM,L lay
  class P1,P2 param
  class OPT upd
```

```text
[점수 만들기] Forward + Loss
x_batch (128, 784) → Affine 1 (128, 128) → ReLU (128, 128) → Affine 2 = logits (128, 10) → SoftmaxWithLoss → loss (scalar)

[책임 나누기] Backward
dlogits (128, 10) → Affine 2: dW2 (128, 10), db2 (10,), dx (128, 128) → ReLU (128, 128)
                  → Affine 1: dW1 (784, 128), db1 (128,), dx (128, 784, 쓰이지 않음)

[제자리에서 고치기] Update
params[key] -= lr * grads[key]     W1, b1, W2, b2 (101,770개)
```

**순서가 이래야 하는 이유**

- **Loss → Backward:** backward의 출발점 `dlogits = (p − onehot) / B`는 loss를 계산할 때 저장한 확률 p와 정답으로 만든다.
- **Backward는 Forward 직후:** 각 층은 forward 때 저장한 값(Affine의 x, ReLU의 mask)으로 gradient를 계산한다. 사이에 다른 batch를 forward하면 저장값이 덮어써진다.
- **Update는 Backward 다음:** backward 중간에 W가 바뀌면 `dx = dout @ W.T`가 forward 때와 다른 W로 계산된다.

## 2. 핵심 구현

### 2.1 Affine

`out = x @ W + b` · `dW = x.T @ dout` · `db = dout.sum(axis=0)` · `dx = dout @ W.T`

- **shape:** x (B, in) @ W (in, out) = (B, out). b (out,)는 broadcasting으로 B개 행에 똑같이 더해진다.
- **`dW = x.T @ dout`:** `W[i, j]`는 그림마다 `x[n, i]`에 곱해졌으므로 gradient는 `Σₙ x[n, i] · dout[n, j]`다. x를 전치하면 행렬곱이 그림 축(B)을 한 번에 합산한다.
- **`db`를 batch 방향으로 합산:** b는 모든 그림에 똑같이 더해졌으므로, loss 변화는 그림별 변화의 합이다.
- **`self.x` 저장:** backward는 dout만 받는데 dW에는 forward 때의 x가 필요하다.

### 2.2 ReLU

`mask = (x <= 0)` · forward: `out = x.copy(); out[mask] = 0` · backward: `dx = dout.copy(); dx[mask] = 0`

- **gradient가 0인 칸:** forward 때 꺼진 칸은 입력을 조금 바꿔도 출력이 0이라 loss가 변하지 않는다. 켜진 칸은 기울기 1로 그대로 통과한다.
- **필요한 이유:** ReLU가 없으면 `x@W1@W2 = x@(W1W2)`라 두 층이 한 층으로 접힌다(2.5절, 정확도 53%).

### 2.3 SoftmaxWithLoss

`p = softmax(logits − 행 최댓값)` · `loss = −mean(log(clip(p[정답], 1e-7, 1)))` · `dx = (p − onehot) / B`

- **logits vs 확률:** logits는 범위 제한 없는 점수, 확률은 0~1이고 행 합이 1이다. 예측(argmax)은 logits로 충분하다.
- **max-shift:** `exp(z − c) = exp(z) / exp(c)`라 확률은 같고 exp overflow(inf/inf = nan)만 막는다.
- **초기 loss `ln(10)`:** 모든 logits가 같으면 확률이 1/10이라 −ln(1/10) ≈ 2.3026이다.
- **`(p − onehot) / B`의 의미:** 정답 칸(p − 1 < 0)은 올리고, 오답 칸(+p)은 헷갈리게 한 만큼 내린다. 행 합은 항상 0이다(MNIST 128장에서 최대 2.6e-18). `/ B`는 loss가 batch 평균이기 때문이다(빠뜨리면 2.5절).

### 2.4 SGD와 학습 루프

`params[key] -= lr * grads[key]` · `forward → criterion.forward → model.backward(criterion.backward()) → optimizer.update`

- **제자리 갱신:** 레이어의 `self.W`와 `model.params["W1"]`은 같은 배열이다. `params[key] = ...`로 새 배열을 대입하면 dict만 바뀌고 레이어는 옛 W를 계속 쓴다(2.5절).
- **zero_grad가 없는 이유:** `Affine.backward`가 `self.dW`를 `=`로 덮어쓰므로 매 걸음 새 gradient가 된다.

### 2.5 고장 실험실: 한 줄을 틀리면

같은 2층 구조를 `docs/failure_lab.py`에 따로 구현해 나선형 점 300개(3종류)에 학습시키며, 2.1~2.4의 핵심 줄을 하나씩 일부러 틀렸다. 팀 `src/` 코드를 직접 틀려 테스트로 확인한 결과는 5.1절에 있다. 설정은 확인용(은닉 32, B 32, lr 0.5, 150 epoch)이다. 재현: `python docs/failure_lab.py docs/failure-lab.png`

![고장별 loss 곡선과 결정 경계](docs/failure-lab.png)

| 고장 | 바꾼 코드 | 결과 (loss, 정확도) | 이유 |
| --- | --- | --- | --- |
| 정상 | — | 0.07, **98%** | 기준선 |
| `/B` 누락 (2.3) | backward에서 `/ batch_size` 삭제 | 2.5~6 사이에서 튐, 33% | gradient가 32배 → 실효 lr 16 |
| 새 배열 대입 (2.4) | `params[key] = params[key] − lr*grad` | 1.17에서 평평, 29% | 레이어가 옛 W를 계속 씀 |
| ReLU 제거 (2.2) | layers에서 `ReLU()` 삭제 | 0.77에서 멈춤, 53% | 한 층 선형이라 직선 경계뿐 |
| W 0 초기화 | `W1`, `W2`를 `np.zeros`로 | ln 3 = 1.10에 고정, 33% | ReLU가 전부 꺼져 gradient가 안 흐름 |
| lr 0.02 | `SGD(lr=0.02)` | 0.54, 아직 내려가는 중, 78% | 고장이 아니라 느림 |

**어느 경우에도 에러 메시지는 없었다.** 그래서 정확도가 아니라 3절의 단위 테스트와 gradient check로 구현을 확인했다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Affine 8/8, ReLU 5/5, SoftmaxWithLoss 11/11, SGD 4/4 통과 | 값과 shape |
| 초기 loss | 학습 전 모델, MNIST 128장 | 2.4359 (`ln(10)` = 2.3026, 정상 범위 2.0~2.8 안) | 출력층 forward |
| gradient check | 테스트 2개: ① hidden 16, 정규분포 입력 8장, 파라미터별 6곳 ② hidden 32, 0~1 입력 16장, 파라미터별 4곳. 허용 1e-6 | 2개 모두 통과. 최대 상대 오차 둘 다 0.00e+00 | backward 수학적 일치 |
| 학습 Smoke (Adam) | 인공 데이터 1,000장, Adam lr 0.001, 5 epoch | loss 1.650 → 0.007 | 네 단계 연결 |
| 학습 Smoke (SGD) | 인공 데이터 1,000장, **SGD lr 0.1**, 5 epoch (baseline과 같은 optimizer) | loss 1.638 → 0.076, 파라미터 4개 모두 변함 | `SGD.update`의 제자리 갱신 |
| 전체 테스트 | `python -m pytest tests/ -v` | **36/36 통과** (gradient check 2, Smoke 6 포함) | 전체 불변조건 |
| shape trace | `selfcheck.py --all` (그림 2장, hidden 16인 작은 모델) | (2, 784) → (2, 16) → (2, 16) → (2, 10) | 층 연결 순서와 shape |

- **gradient check 오차 0.00e+00:** 차이가 정확히 0이라는 뜻이 아니다. 두 gradient 차이가 `atol` 1e-8 이하면 상대 오차를 0으로 기록하는 제공 코드 규칙 때문에, 검사한 모든 위치의 차이가 1e-8 이하였다는 의미다.
- **SGD Smoke가 중요한 이유:** 2.5절에서 본 것처럼 `params[key] = ...`로 새 배열을 대입하면 에러 없이 loss만 안 내려간다. 이 테스트는 baseline과 같은 SGD로 loss 감소와 파라미터 변화를 함께 확인하므로 그 실수를 잡는다.
- **구현이 맞는지는 정확도가 아니라 이 표로 판단했다.** 정확도는 모델 크기와 학습 설정에 따라 달라지므로 구현 정답의 기준이 될 수 없다. 인공 데이터 정확도 검사도 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 (epoch당 469번 update) |
| 파라미터 수 | 101,770 (W1 100,352 + b1 128 + W2 1,280 + b2 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 (10 epoch 동안 매번 감소) |
| 관찰한 정확도 | 테스트 97.05% (학습 전 9.87%), 학습 데이터 97.72% |
| 실행 시간 | 211.2초, epoch당 약 21초 (로컬 CPU) |

```text
정답    : 7 2 1 0 4 1 4 9 5 9
학습 전 : 3 2 2 3 2 2 2 2 1 0
학습 후 : 7 2 1 0 4 1 4 9 6 9
```

**학습 전후 비교** 학습 전에는 무작위 초기 가중치 때문에 대부분 2로 예측했고, 정확도 9.87%는 10개 중 하나를 찍는 수준이다. 학습 후에는 테스트 앞 10장 중 9장을 맞혔고, 5를 6으로 틀렸다.

**loss 변화** loss는 1→2 epoch에서 가장 크게 줄고 뒤로 갈수록 덜 준다. 맞히는 그림이 늘수록 `p − onehot`이 작아져 gradient도 작아지기 때문이다.

**정확도 해석**

- 97.05%는 테스트 10,000장 중 약 295장을 틀렸다는 뜻이다. 784 → 128 → 10 구조의 2층 신경망을 SGD로 10 epoch 학습했을 때 나오는 일반적인 수준이다.
- 오답이 남은 것은 구현 버그가 아니라 모델의 한계다. 구현이 맞는지는 정확도가 아니라 3절(테스트 36/36, gradient check, SGD Smoke)로 확인했다. 실제로 구현이 틀리면 2.5절처럼 loss가 내려가지 않거나 정확도가 찍기 수준(약 10%)에 머문다.
- 이 모델은 픽셀 784개를 한 줄로 펴서 보므로, 획의 위치가 조금 달라도 다른 입력이 된다. 5와 6처럼 일부 획만 다른 숫자는 이 구조에서 헷갈릴 수 있다.
- 학습 데이터(97.72%)와 테스트(97.05%) 차이가 0.7%p라 과적합은 거의 없다.
- 정확도를 더 올리려면 은닉 크기나 epoch를 늘리거나, 그림의 2차원 구조를 쓰는 CNN으로 바꿀 수 있다. 이번 과제는 고정 baseline 1회 실행이 목표라 하지 않았다.

## 5. 오류와 해결 과정

### 5.1 의도적으로 재현한 오류 (2.5절 고장 실험실)

에러 없이 학습만 망가지는 실수가 테스트에 잡히는지 확인하려고, 완성된 코드에서 한 줄씩 일부러 틀린 뒤 전체 테스트를 돌리고 되돌렸다.

| 재현한 실수 | 증상 | 원인 | 잡아낸 테스트 |
| --- | --- | --- | --- |
| `SoftmaxWithLoss.backward`에서 `/ batch_size` 삭제 | 실행 에러 없음. 2.5절에서 loss가 2.5~6 사이에서 튐 | gradient가 B배 → 실효 lr이 B배 | 4개 실패: `test_backward_value`, `test_backward_divides_by_batch_size`, gradient check 2개 |
| `SGD.update`를 `params[key] = params[key] − lr * grads[key]`로 변경 | 실행 에러 없음. loss가 처음 값에서 평평 | dict만 새 배열을 가리키고 레이어는 옛 W를 씀 | 2개 실패: `test_update_is_in_place`, `test_loss_decreases_with_sgd` |

### 5.2 버그로 의심했지만 아니었던 것

| 의심한 것 | 확인한 방법 | 결론 |
| --- | --- | --- |
| MNIST 테스트 앞 10장 중 1장(5를 6으로)을 틀려서, 구현이 덜 된 것이 아닌지 | 전체 테스트 36/36, gradient check, SGD Smoke 재실행. 학습 전 9.87% → 학습 후 97.05% | 구현 문제가 아니라 모델 한계. 정확도는 구현 정답의 기준이 아니다 |

## 6. 참고와 AI 사용 기록

**활용 원칙** 코드를 통째로 받기보다, **직접 작성한 코드의 오류 원인 분석 → 꼬리 질문으로 개념 교정 → 학습 노트 정리 → 발표·보고서 구성** 순서로 튜터처럼 활용했다. ReLU 코드처럼 AI가 제시한 코드를 받은 경우도 아래에 그대로 적었다.

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI (Claude) | 신경망 전체 구조, forward·backward 개념, Affine backward 식의 유도(숫자 예시, for문과 행렬곱 비교) | Affine forward·backward는 설명을 듣고 직접 작성 | 단위 테스트, for문 버전과 `x.T @ dout` 결과 비교 |
| AI (Claude) | ReLU forward·backward 코드를 AI가 제시 | mask 개념을 먼저 학습한 뒤 코드를 받아 입력 | `test_relu.py` 5/5, 2×2 배열로 mask 동작 확인 |
| 강의 자료 + AI (Claude) | 신경망 기초·역전파 강의 PDF와 `mnist-lab` 구현 가이드를 먼저 공유해, NumPy만 쓰는 제약과 주의사항(`np.clip`, 제자리 갱신)을 기준으로 질문 | 자료를 먼저 읽고 과제 제약을 정리 | 답변을 과제 원문과 제공 코드 docstring과 대조 |
| AI (Claude) | 질의응답과 개인 메모를 학습 노트(Obsidian)로 주제별 정리 | 개인 메모를 먼저 작성 | 학습 정리용이라 코드 검증 대상은 아님 |
| AI (Claude) | README·REPORT 0~5절 문서 초안, 흐름 지도, 고장 실험실 스크립트(`docs/failure_lab.py`), MNIST 분석 스크립트(`docs/mnist_analysis.py`), 4분 발표 대본 | 과제 10.1절 항목을 기준으로 보고서 구성과 발표 순서를 먼저 정함 | 문서의 식을 `src/` 코드와 대조, 손 계산·연산량을 NumPy로 재계산, 고장 실험실 재실행, 5.1절의 테스트 실패 직접 확인, `pytest` 36/36 |

## 7. 회고

### 이제 설명할 수 있는 것
- **shape 흐름:** (128, 784) → (128, 128) → (128, 10) → loss 하나. backward는 같은 길을 거꾸로 내려간다.
- **`@`와 `*`:** 행렬곱과 원소별 곱은 다르다. Affine은 가운데 축이 맞아야 한다.
- **저장해 두는 이유:** `self.x`, `mask`, `y_prob`가 없으면 backward를 계산할 수 없다.
- **`(p − onehot) / B`:** 정답은 올리고 오답은 내리는 한 줄. 행 합은 항상 0이다.
- **제자리 갱신:** `=`가 아니라 `-=`. 레이어와 params가 같은 배열을 보고 있다.

### 아직 남은 질문
- **Softmax의 Jacobian:** 묶은 결과는 쓸 수 있지만, 따로 미분하는 과정은 끝까지 따라가지 못했다.
- **He 초기화의 √2:** ReLU 때문이라는 건 알지만, 분산이 유지되는 계산은 아직 못 해 봤다.
- **헷갈리는 숫자:** 모델이 5를 6처럼 특정 숫자를 왜 헷갈리는지는 더 파 봐야 한다.

### 다시 한다면
- **문법부터:** 식을 의심하기 전에 변수 이름, 괄호, shape부터 본다.
- **backward 직후 gradient check:** 에러 없는 실수는 loss 곡선만 봐서는 늦게 알게 된다.
- **정확도는 결과, 테스트는 근거:** 구현이 맞는지는 테스트로 판단한다.
