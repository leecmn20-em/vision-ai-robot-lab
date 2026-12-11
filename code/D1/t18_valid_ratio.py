"""D1 t18 — 장마다 빈 픽셀의 비율을 구한다. 여기서는 NaN만 빈 픽셀로 센다. 카메라 depth는 0 이하도 빈 픽셀로 본다(2_capture.py).

실행: python t18_valid_ratio.py
"""

import numpy as np

stack = np.array([
    [[500.0, np.nan], [400.0, 410.0]],
    [[500.4, np.nan], [np.nan, np.nan]],
    [[499.8, 601.0], [400.1, 409.0]],
], dtype=np.float32)  # 3장, 2×2 픽셀

# TODO(빈칸): 장 번호 축(0)은 남기고, 세로·가로 두 축으로 평균을 낸다. 축 두 개는 괄호로 묶어 (a, b) 꼴로 쓴다.
ratio = np.isnan(stack).mean(axis=(1,2))
for i, r in enumerate(ratio):
    print(f"{i}번 장: 빈 픽셀 {r:.0%}")
