"""D1 t01 — 영상은 숫자 배열이다. 4×5 흑백 영상을 만들고 한 픽셀을 읽는다.

실행: python t01_array.py
"""

import numpy as np

# uint8: 0~255 정수 하나를 8비트(1바이트)에 담는 자료형. 영상 픽셀 값에 쓴다
img = np.array([[10, 20, 30, 40, 50],
                [60, 70, 80, 90, 100],
                [110, 120, 130, 140, 150],
                [160, 170, 180, 190, 200]], dtype=np.uint8)
print("shape:", img.shape)  # (세로, 가로)
print("dtype:", img.dtype)

# TODO(빈칸): 세로 1, 가로 3인 픽셀(v=1, u=3)의 값을 꺼낸다. 배열은 [세로, 가로] 순서다.
value = img[0,2]
print("v=1, u=3 값:", value)
