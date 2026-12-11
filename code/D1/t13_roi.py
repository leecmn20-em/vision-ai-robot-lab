"""D1 t13 — 영역의 depth를 한 값으로 줄인다. 평균과 중앙값을 비교한다.

실행: python t13_roi.py
"""

import numpy as np

depth = np.array([[500, 501, 499, 500],
                  [502, np.nan, 500, 380],  # 380: 튄 값
                  [500, 499, np.nan, 501]], dtype=np.float32)
roi = depth[0:3, 0:4]  # ROI(관심 영역, region of interest): 값을 읽을 네모. [세로 범위, 가로 범위]

print("mean:", np.mean(roi))  # NaN이 하나라도 있으면 nan
print("nanmean:", np.nanmean(roi))  # NaN은 빼지만 튄 값에 끌려간다

# TODO(빈칸): NaN을 빼고 가운데 값(중앙값, median)을 구한다. 위 줄 np.nanmean처럼 NaN을 빼는 np.nan 함수를 쓴다.
print("nanmedian:", np.nanmedian(roi))
