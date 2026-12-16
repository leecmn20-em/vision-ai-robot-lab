"""D4 t05 — 두 마스크가 겹친 정도(IoU). 3_evaluate.py의 iou()와 같은 계산 (거기서는 겹친 넓이를 inter에 먼저 담아 둔다).

실행: python t05_iou.py
"""

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()  # 둘 중 하나라도 1인 칸 수 = 합친 넓이
    if union == 0:
        return 0.0
    # TODO(빈칸): 겹친 넓이(둘 다 1인 칸 수, np.logical_and로 센다)를 합친 넓이 union으로 나눠 IoU(0~1)를 낸다.
    return float(np.logical_and(a,b).sum()/union)


truth = np.zeros((10, 10), bool)
truth[2:8, 2:8] = True  # 6 x 6 = 36칸
for dx in (0, 2, 6):
    pred = np.zeros((10, 10), bool)
    pred[2:8, 2 + dx : 8 + dx] = True  # 정답을 오른쪽으로 dx칸 민 모델 마스크
    print(f"{dx}칸 밀면 IoU {iou(truth, pred):.3f}")
print("둘 다 비면 IoU", iou(np.zeros((3, 3), bool), np.zeros((3, 3), bool)))
