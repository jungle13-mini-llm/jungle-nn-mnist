# -*- coding: utf-8 -*-
"""
REPORT 4절 보강용 MNIST baseline 분석 (약 3~4분).

baseline(hidden 128, SGD lr 0.1, batch 128, 10 epoch, seed 0)을 한 번 학습하고 다음을 출력한다.
- epoch별 loss
- 테스트 정확도와 오답 수
- 가장 많이 헷갈린 (정답 → 예측) 쌍 5개
- 숫자별 정확도
- 테스트 앞 10장의 예측과 확률, 틀린 그림의 정답/예측 확률
그리고 오답 그림 16장을 docs/mnist-errors.png로 저장한다.

실행 (프로젝트 루트에서):
    python docs/mnist_analysis.py
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_mnist  # noqa: E402
from losses import SoftmaxWithLoss  # noqa: E402
from network import TwoLayerNet  # noqa: E402
from optimizers import SGD  # noqa: E402
from training import evaluate, train  # noqa: E402


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist(str(ROOT / "data"))

    model = TwoLayerNet(input_size=784, hidden_size=128, output_size=10, seed=0)
    before_acc, _ = evaluate(model, x_test, y_test)

    start = time.time()
    history = train(model, SoftmaxWithLoss(), SGD(lr=0.1), x_train, y_train,
                    epochs=10, batch_size=128, seed=0, verbose=True)
    elapsed = time.time() - start

    test_acc, n_params = evaluate(model, x_test, y_test)
    train_acc, _ = evaluate(model, x_train, y_train)
    prob = softmax(model.predict(x_test))
    pred = prob.argmax(axis=1)
    wrong = np.flatnonzero(pred != y_test)

    print("\n[1] epoch별 loss")
    print(" | ".join(f"{i + 1}: {v:.4f}" for i, v in enumerate(history)))

    print("\n[2] 정확도")
    print(f"학습 전 {before_acc:.2f}% → 테스트 {test_acc:.2f}%, 학습 데이터 {train_acc:.2f}%")
    print(f"테스트 오답 {len(wrong)} / {len(y_test)}장, 파라미터 {n_params:,}개, 학습 {elapsed:.1f}초")

    print("\n[3] 가장 많이 헷갈린 (정답 → 예측) 쌍")
    pairs = {}
    for i in wrong:
        key = (int(y_test[i]), int(pred[i]))
        pairs[key] = pairs.get(key, 0) + 1
    for (t, p), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:5]:
        print(f"{t} → {p}: {n}장")

    print("\n[4] 숫자별 정확도")
    print(" | ".join(f"{d}: {np.mean(pred[y_test == d] == d) * 100:.1f}%" for d in range(10)))

    print("\n[5] 테스트 앞 10장")
    print("정답 : " + " ".join(str(int(v)) for v in y_test[:10]))
    print("예측 : " + " ".join(str(int(v)) for v in pred[:10]))
    for i in range(10):
        if pred[i] != y_test[i]:
            print(f"#{i}: 정답 {y_test[i]} 확률 {prob[i, y_test[i]] * 100:.1f}%, "
                  f"예측 {pred[i]} 확률 {prob[i, pred[i]] * 100:.1f}%")

    if len(wrong):
        confident = np.mean(prob[wrong, pred[wrong]] > 0.9) * 100
        print(f"\n[6] 오답 중 90% 넘게 확신하고 틀린 비율: {confident:.1f}%")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
        for ax, i in zip(axes.flat, wrong[:16]):
            ax.imshow(x_test[i].reshape(28, 28), cmap="gray_r")
            ax.set_title(f"{y_test[i]}→{pred[i]} ({prob[i, pred[i]] * 100:.0f}%)", fontsize=9)
            ax.axis("off")
        fig.suptitle("Test errors: true → predicted (confidence)", fontsize=11)
        out = ROOT / "docs" / "mnist-errors.png"
        fig.savefig(out, dpi=120, bbox_inches="tight")
        print(f"\n오답 그림 저장: {out.relative_to(ROOT)}")
    except ImportError:
        print("\nmatplotlib이 없어 오답 그림은 건너뜀")


if __name__ == "__main__":
    main()
