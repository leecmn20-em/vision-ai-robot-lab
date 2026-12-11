"""D1 t06 — 0~255 값에 색을 입히고, 빈 픽셀은 검정으로 칠한다.

실행: python t06_colormap.py
조작: 아무 키 = 종료
"""

import cv2
import numpy as np

depth = np.array([[300.0, 400.0, np.nan],
                  [500.0, np.nan, 600.0]], dtype=np.float32)
valid = np.isfinite(depth)
gray = np.zeros(depth.shape, np.uint8)
gray[valid] = (depth[valid] - 300) / 300 * 255  # uint8 배열에 넣으면 소수점은 버린다

# colormap: 0~255 값마다 색을 정해 둔 표. COLORMAP_JET은 작은 값을 파랑, 큰 값을 빨강 쪽으로 칠한다
view = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
print("NaN 자리 색 (칠하기 전):", view[0, 2])

# TODO(빈칸): 빈 픽셀을 검정(0, 0, 0)으로 칠한다. valid는 잰 픽셀이 True다. ~valid는 valid의 True와 False를 뒤집는다.
view[~valid] = 0
print("NaN 자리 색 (칠한 뒤):", view[0, 2])

cv2.imshow("colormap", cv2.resize(view, (300, 200), interpolation=cv2.INTER_NEAREST))
cv2.waitKey(0)
cv2.destroyAllWindows()
