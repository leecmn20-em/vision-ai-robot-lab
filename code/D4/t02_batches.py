"""D4 t02 — 사진 순서를 섞고 BATCH장씩 끊어 읽는다. 2_train_maskrcnn.py 학습 반복의 `for i in range(…)` 줄과 같다.

실행: python t02_batches.py
"""

import numpy as np

BATCH = 2
rng = np.random.default_rng(0)
order = rng.permutation(5)  # 학습용 사진 5장의 번호를 섞는다
print("순서:", order.tolist())
# TODO(빈칸): i가 0, BATCH, 2*BATCH, ... 로 늘어나게 하는 range (끝은 len(order) 미만)
# 사용법: range(시작, 끝, 간격)은 시작에서 끝 앞까지 간격씩 늘어나는 수열이다. 예: range(1, 10, 3)은 1, 4, 7.
for i in range(0, len(order), BATCH):
    batch = order[i : i + BATCH]  # 이번에 볼 사진 번호 BATCH개 (마지막은 모자랄 수 있다)
    print(i // BATCH + 1, "번째:", batch.tolist())
