"""D2 t02 — 바닥 depth(물체를 놓기 전 빈 작업대 표면의 depth)에서 지금 depth를 빼면 자리마다 높이가 나온다.

실행: python t02_subtract.py
"""

import numpy as np

floor = np.array([[346.0, 348.0, 350.0, 352.0],  # 바닥 depth
                  [348.0, 350.0, 352.0, 354.0],
                  [350.0, 352.0, 354.0, 356.0]], dtype=np.float32)
scene = np.array([[346.0, 348.0, 350.0, 352.0],  # 물체를 놓은 장면
                  [348.0, 330.0, 332.0, 354.0],
                  [350.0, 352.0, 354.0, 356.0]], dtype=np.float32)

# TODO(빈칸): 높이 = 바닥 depth − 지금 depth (위 floor, scene 배열을 쓴다)
height = floor-scene
print(height)
print("5 mm보다 높은 칸:", int((height > 5).sum()))
