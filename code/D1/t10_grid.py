"""D1 t10 — depth map 전체를 한 번에 (X, Y, Z) 점으로 바꾼다. 픽셀마다 반복하지 않고 배열 계산으로 한다. 3_depth_to_ply.py 빈칸 1과 같은 줄이다.

실행: python t10_grid.py
"""

import numpy as np

depth = np.array([
    [500.0, 500.0, np.nan],
    [500.0, 520.0, 520.0],
], dtype=np.float32)  # 세로 2 × 가로 3, mm
fx = fy = 100.0
cx, cy = 1.0, 0.5  # 연습 내부 파라미터 (px)
h, w = depth.shape

# TODO(빈칸): 픽셀마다 가로 번호 u와 세로 번호 v를 담은 배열 두 개를 depth와 같은 모양으로 만든다.
# np.meshgrid에 가로 번호 목록 np.arange(w)와 세로 번호 목록 np.arange(h)를 넣는다. 넣는 순서는 문서에서 찾는다.
u, v = np.meshgrid(np.arange(w),np.arange(h))
print("u:")
print(u)
print("v:")
print(v)

x = (u - cx) * depth / fx
y = (v - cy) * depth / fy
xyz = np.stack([x, y, depth], axis=-1)  # (세로, 가로, 3)
print("xyz 모양:", xyz.shape)

valid = np.isfinite(depth)  # 빈 픽셀은 점이 없다
points = xyz[valid]  # (잰 픽셀 수, 3)
print("점 개수:", len(points))
print(np.round(points, 1))
