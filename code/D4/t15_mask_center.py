"""D4 t15 — 두 마스크의 중심이 몇 px 떨어졌는지 잰다. 3c_mask_center.py가 물체마다 하는 계산이다.

실행: python t15_mask_center.py
"""

import cv2
import numpy as np

truth = np.zeros((120, 160), np.uint8)
truth[30:90, 40:120] = 1  # 정답: 세로 60 × 가로 80
model = np.zeros((120, 160), np.uint8)
model[30:90, 50:140] = 1  # 모델: 오른쪽으로 10 px 밀리고 10 px 더 넓다


def center(mask):
    """마스크를 감싼 가장 작은 회전 사각형의 중심 (u, v). D5가 로봇 목표로 쓰는 점이다."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    (u, v), _, _ = cv2.minAreaRect(contours[0])
    return u, v


(tu, tv), (mu, mv) = center(truth), center(model)
# TODO(빈칸): 두 중심 (tu, tv)와 (mu, mv) 사이 거리(px).
# 사용법: np.hypot(a, b)는 √(a² + b²)를 낸다. 예: np.hypot(3, 4)는 5.0. a와 b에 가로 차이와 세로 차이를 넣는다.
gap = ____
iou = np.logical_and(truth, model).sum() / np.logical_or(truth, model).sum()
print(f"정답 중심 ({tu:.1f}, {tv:.1f})  모델 중심 ({mu:.1f}, {mv:.1f})")
print(f"IoU {iou:.2f}  중심 오차 {gap:.1f} px")
