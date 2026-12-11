"""D1 t17 — 같은 픽셀이 장마다 얼마나 달라지는지 표준편차(값이 평균에서 흩어진 정도, 단위 mm)로 잰다.

실행: python t17_nanstd.py
"""

import numpy as np

stack = np.array([
    [[500.0, 600.0], [400.0, np.nan]],
    [[500.4, 603.0], [400.0, 455.0]],
    [[499.8, 597.5], [400.1, np.nan]],
], dtype=np.float32)  # 3장, 2×2 픽셀

# TODO(빈칸): 픽셀마다 장 방향(axis=0)으로 표준편차를 구한다. stack은 (장, 세로, 가로) 순서다.
# NaN은 빼야 하므로 t11의 np.nanmean처럼 NaN을 빼는 np.nan 함수를 쓴다.
jitter = np.nanstd(stack, axis=0)
print("노이즈 (mm):")
print(np.round(jitter, 2))

count = np.isfinite(stack).sum(axis=0)
print("잰 장 수:")
print(count)
