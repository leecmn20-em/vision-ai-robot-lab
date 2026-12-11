"""D1 t21 — depth 한 장에 중앙값 필터(cv2.medianBlur)를 걸어 튄 값을 줄인다. 이웃 픽셀 3×3칸의 중앙값으로 각 픽셀을 바꾼다.

실행: python t21_median_blur.py
- cv2.medianBlur는 NaN을 제대로 다루지 못한다(NaN끼리 크기를 비교할 수 없다). 그래서 빈 픽셀을 0으로 채운 사본에 걸고, 원래 빈 픽셀은 다시 빈 채로 돌려놓는다.
- float32 배열에는 창 크기(ksize)로 3 또는 5만 쓸 수 있다. 7을 넣으면 오류가 난다.
"""

import cv2
import numpy as np

depth = np.array([
    [500, 500, 500, 460, 500, 500, 500],
    [500, 500, 500, 460, 500, 500, 500],
    [500, np.nan, 500, 460, 560, 500, 500],  # 560은 혼자 튄 값, 460은 폭 1픽셀인 얇은 물체
    [500, 500, 500, 460, 500, 500, 500],
    [500, 500, 500, 460, 500, 500, 500],
], dtype=np.float32)

valid = np.isfinite(depth) & (depth > 0)  # 잰 픽셀
filled = np.where(valid, depth, 0).astype(np.float32)  # 빈 픽셀을 0으로 채운 사본
# TODO(빈칸): filled에 3×3 중앙값 필터를 건다. cv2.medianBlur(배열, 창 크기)
blurred = cv2.medianBlur(filled, 3)
blurred[~valid] = np.nan  # 원래 빈 픽셀은 빈 채로 둔다 (없는 depth를 만들어 채우지 않는다)
blurred[blurred <= 0] = np.nan  # 이웃 대부분이 비어 0이 된 픽셀도 빈 픽셀로 본다

print("필터 전, 2행:", depth[2])
print("필터 후, 2행:", np.round(blurred[2], 1))
print("튄 값 560의 자리 (2, 4):", blurred[2, 4])
print("얇은 물체 460의 자리 (1, 3):", blurred[1, 3])
