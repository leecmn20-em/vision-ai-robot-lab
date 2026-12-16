"""D4 t17 — 같은 물체로 보는 기준 IOU_MIN을 올리면 정검출이 몇 개 남는지 센다. 3e_iou_sweep.py가 IOU_MIN마다 다시 세는 것과 같은 판단.

실행: python t17_iou_min.py
"""

import numpy as np

ious = np.array([0.97, 0.93, 0.91, 0.88, 0.72, 0.55])  # 짝지은 물체 6개의 IoU
for level in (0.5, 0.75, 0.9):
    # TODO(빈칸): IoU가 level 이상인 물체 수.
    # 사용법: 배열 >= 값은 True/False 배열이다. .sum()은 True의 개수를 센다. 예: (np.array([1, 5, 9]) >= 5).sum()은 2.
    kept = ____
    print(f"IOU_MIN {level}: 정검출 {kept}개, "
          f"짝을 잃은 물체 {len(ious) - kept}개")
