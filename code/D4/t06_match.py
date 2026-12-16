"""D4 t06 — 점수 높은 검출부터, 아직 짝이 없는 정답 중 IoU가 가장 큰 것과 짝짓는다. 3_evaluate.py의 match()와 같은 줄.

실행: python t06_match.py
"""

import numpy as np

IOU_MIN = 0.5
# 행 = 검출 (점수 높은 순), 열 = 정답, 값 = IoU
ious = np.array([[0.90, 0.10, 0.00],
                 [0.55, 0.70, 0.00],
                 [0.00, 0.00, 0.30]])
pairs, used = {}, set()
for p, row in enumerate(ious):
    best, best_iou = -1, IOU_MIN
    for t, v in enumerate(row):
        # TODO(빈칸): 아직 짝이 없는 정답이고 지금까지의 최고 IoU 이상이면 True
        if (t not in used) and v>=best_iou :
            best, best_iou = t, v
    if best >= 0:
        pairs[p] = (best, float(best_iou))
        used.add(best)
print("짝:", pairs)
print("짝 없는 검출:", [p for p in range(len(ious)) if p not in pairs])
print("짝 없는 정답:", [t for t in range(ious.shape[1]) if t not in used])
