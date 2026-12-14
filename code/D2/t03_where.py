"""D2 t03 — 둘 다 잰 픽셀만 빼고, 나머지는 높이 0으로 둔다.

실행: python t03_where.py
"""

import numpy as np

floor = np.array([[600.0, np.nan, 600.0],
                  [600.0, 600.0, 0.0]], dtype=np.float32)  # 0도 빈 픽셀로 본다
depth = np.array([[600.0, 580.0, np.nan],
                  [575.0, 600.0, 580.0]], dtype=np.float32)
valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)

print("그냥 뺀 값:")
print(floor - depth)
# TODO(빈칸): valid인 칸은 floor - depth, 아닌 칸은 0. np.where(조건, 참일 때 값, 거짓일 때 값)를 쓴다.
# 사용법: np.where(조건, 참일 때 값, 거짓일 때 값) → 칸마다 골라 담은 배열. 예: np.where(x > 0, x * 2, -1)  (x가 양수인 칸은 x * 2, 나머지는 -1)
height = np.where(valid, floor-depth, 0).astype(np.float32)
print("높이:")
print(height)
