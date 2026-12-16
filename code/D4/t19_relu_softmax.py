"""D4 t19 — 활성화 함수 ReLU와 클래스 점수 softmax를 손으로 계산한다. 설명 3의 ReLU·softmax 쪽과 같은 계산이다.

실행: python t19_relu_softmax.py
"""

import math

# 층 하나가 낸 값 (ReLU 전)
values = [2.0, -1.0, 0.5, -3.0]
# TODO(빈칸): ReLU — 0보다 작은 값은 0, 나머지는 그대로 둔다.
# 사용법: max(0.0, v)는 v와 0 중 큰 값이다. 리스트 안에 for를 쓰면 값마다 계산한다. 예: [v * 2 for v in values]
relu = ____
print("ReLU 전", values)
print("ReLU 후", relu)

# 클래스 층이 낸 값 (softmax 전. 순서: 배경, 빨간상자, 파란상자)
logits = [0.5, 3.0, 2.0]
exps = [math.exp(v) for v in logits]
# TODO(빈칸): softmax — 값마다 exp를 exp 합으로 나눠 합이 1인 확률로 만든다.
# 사용법: sum(exps)는 exps를 모두 더한 값이다.
probs = ____
print("확률", [round(p, 3) for p in probs], "합", round(sum(probs), 3))
print(f"가장 큰 클래스 {probs.index(max(probs))}번, 점수 {max(probs):.2f}")
