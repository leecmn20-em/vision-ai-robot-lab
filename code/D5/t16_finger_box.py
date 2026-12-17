"""D5 t16 — 손가락 사각형의 한 꼭짓점을 물체 각도만큼 돌려 사진 위치로 바꾼다.

실행: python t16_finger_box.py
"""

import numpy as np

u, v = 800.0, 500.0  # 물체 중심 (px)
angle = 30.0  # 물체 긴 변 방향 (°). 화면에서 +는 시계 방향
px_per_mm = 5.0  # Z = 362 mm일 때 fx ÷ Z
dx, dy = 10.0, 40.0  # 꼭짓점의 중심 기준 위치 (mm). dx는 긴 변 방향, dy는 짧은 변 방향
c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))

print("각도 0°면 꼭짓점:", round(u + dx * px_per_mm, 1), round(v + dy * px_per_mm, 1))
print("x 방향:", round(u + (dx * c - dy * s) * px_per_mm, 1))
# TODO(빈칸): 돌린 y를 쓴다. x는 dx * c - dy * s였다.
# 사용법: 회전은 x' = x·cos − y·sin, y' = x·sin + y·cos다. 위 줄의 x'와 짝이 되는 y' 식을 쓰고 px_per_mm를 곱해 mm를 px로 바꾼다.
y_px = round(v + (____) * px_per_mm, 1)
print("y 방향:", y_px)
