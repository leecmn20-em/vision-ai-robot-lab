"""D5 t13 — 같은 장면을 여러 번 찍은 depth를 픽셀마다 중앙값으로 합친다. 한 장에서 빈 픽셀이던 칸이 다른 장에 값이 있으면 합친 값은 그 값을 쓴다.

실행: python t13_median_stack.py
"""

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="All-NaN slice")  # 5장 모두 빈 칸이면 nan이 나오는 것은 정상이다

# 같은 자리를 5번 찍은 depth 6칸 (mm). 줄 하나가 사진 한 장이고 nan은 그 장에서 못 잰 칸이다.
stack = np.array(
    [
        [325.1, 325.4, np.nan, 324.9, np.nan, 326.0],
        [325.3, 325.2, 325.0, 325.1, np.nan, np.nan],
        [324.8, np.nan, 325.1, 325.3, np.nan, 325.6],
        [325.2, 325.5, 324.9, np.nan, np.nan, 325.8],
        [325.0, 325.3, 325.2, 325.0, np.nan, 325.7],
    ]
)

print("첫 장:", stack[0])
# TODO(빈칸): 5장을 칸마다(axis=0) 합치되, nan인 장은 빼고 중앙값을 구한다.
# 사용법: np.nanmedian(배열, axis=0)은 줄(장)끼리 칸마다 nan을 뺀 중앙값을 낸다. 예: np.nanmedian(np.array([[1, np.nan], [3, 4]]), axis=0)은 [2. 4.]
merged = ____
print("5장 중앙값:", merged)
print(f"빈 칸: 첫 장 {int(np.isnan(stack[0]).sum())}칸 → 합친 뒤 {int(np.isnan(merged).sum())}칸")
