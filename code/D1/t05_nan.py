"""D1 t05 — depth map에서 빈 픽셀(NaN)을 찾는다.

실행: python t05_nan.py
"""

import numpy as np

# depth map 흉내: float32, 단위 mm, 빈 픽셀은 NaN
depth = np.array([[412.3, np.nan, 415.0],
                  [520.8, 519.6, np.nan]], dtype=np.float32)
print("depth == np.nan:")
print(depth == np.nan)  # 전부 False. NaN은 ==로 찾을 수 없다

# TODO(빈칸): 잰 픽셀은 True, NaN은 False인 배열을 만든다.
# np.isnan은 반대로 NaN 자리가 True다. 그 결과를 ~로 뒤집어도 되고, 보통 수(유한한 수)인지 묻는 np.is… 함수를 써도 된다.
valid = np.isfinite(depth)
print(valid)
print("잰 픽셀 비율:", valid.mean())
print("잰 값의 최솟값, 최댓값:", depth[valid].min(), depth[valid].max())
