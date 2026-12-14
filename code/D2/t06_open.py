"""D2 t06 — 작은 점 지우기(opening)로 커널(지울 점의 크기를 정하는 네모)보다 작은 흰 점을 지운다.

실행: python t06_open.py
"""

import cv2
import numpy as np

mask = np.zeros((12, 12), np.uint8)
mask[2:8, 2:9] = 255  # 물체 6 × 7칸
mask[10, 10] = 255  # 튄 점 1칸
kernel = np.ones((3, 3), np.uint8)

# TODO(빈칸): cv2.morphologyEx 함수로 작은 점 지우기(opening, cv2.MORPH_OPEN)를 한다.
# 사용법: cv2.morphologyEx(영상, 연산, 커널) → 같은 크기의 결과 영상. 예: cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)  (닫기)
opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
print("opening 전 흰 칸:", int((mask > 0).sum()))
print("opening 후 흰 칸:", int((opened > 0).sum()))
print("튄 점 자리:", mask[10, 10], "→", opened[10, 10])
