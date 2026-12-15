"""D3 t02 — 영상에서 사각형 하나만 잘라 낸다. 2_crop_blobs.py의 빈칸과 같은 줄이다.

실행: python t02_crop_slice.py
"""

import numpy as np

color = np.zeros((6, 8, 3), np.uint8)  # 높이 6, 너비 8
color[2:5, 3:7] = (0, 0, 255)  # 빨간 물체: 가로 4칸, 세로 3칸
x0, y0, x1, y1 = 3, 2, 7, 5

# TODO(빈칸): x0~x1, y0~y1 사각형만 잘라 낸다. 영상은 [행(y), 열(x)] 순서로 가리킨다.
crop = color[y0:y1+1, x0:x1+1]
print("잘라 낸 크기 (행, 열):", crop.shape[:2])
print("빨강이 아닌 칸:", int((crop[:, :, 2] != 255).sum()))
