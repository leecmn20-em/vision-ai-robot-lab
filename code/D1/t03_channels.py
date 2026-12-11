"""D1 t03 — 컬러 영상은 세 장(B, G, R)을 겹친 배열이다.

실행: python t03_channels.py
"""

import numpy as np

img = np.zeros((2, 2, 3), dtype=np.uint8)
img[0, 0] = (255, 0, 0)  # 파랑
img[0, 1] = (0, 255, 0)  # 초록
img[1, 0] = (0, 0, 255)  # 빨강
img[1, 1] = (255, 255, 255)  # 흰색
print("shape:", img.shape)  # (세로, 가로, 채널)

# TODO(빈칸): 빨강 채널만 꺼낸다. OpenCV는 B, G, R 순서로 담는다.
red = img[:, :, 2]
print(red)
