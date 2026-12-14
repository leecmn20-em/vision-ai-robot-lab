"""D2 t12 — 물체 높이는 중심 한 점 대신 덩어리 안 중앙값으로 읽는다.

실행: python t12_region_median.py
"""

import cv2
import numpy as np

height = np.zeros((40, 60), np.float32)
height[10:30, 10:50] = 25.0  # 높이 25 mm 물체
height[18:23, 28:33] = 0.0  # 가운데 반짝여 빈 픽셀이 된 곳 (높이 0)

mask = (height > 5).astype(np.uint8)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)  # 윤곽 안쪽을 모두 칠한다

print("중심 한 점:", height[20, 30])
values = []
for v, u in np.ndindex(height.shape):  # 모든 칸 (v, u)
    # TODO(빈칸): (u, v) 칸이 덩어리 안이면 True인 조건을 쓴다.
    if mask[v,u]==255:
        values.append(height[v, u])
print("덩어리 안 중앙값:", np.median(values))
