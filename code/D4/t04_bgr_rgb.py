"""D4 t04 — OpenCV 컬러(BGR)를 RGB로 뒤집은 사진의 축 순서를 모델 입력 모양(3×세로×가로)으로 바꾼다. detector.py의 to_tensor()에서 `.transpose(2, 0, 1)` 부분과 같다.

실행: python t04_bgr_rgb.py
"""

import numpy as np

color = np.zeros((2, 3, 3), np.uint8)
color[:, :, 0] = 200  # OpenCV는 파랑(B), 초록(G), 빨강(R) 순서
color[:, :, 2] = 40

flipped = color[:, :, ::-1]  # 채널 순서를 뒤집는다 (BGR -> RGB). 모양은 그대로 세로×가로×3
# TODO(빈칸): 세로×가로×3을 3×세로×가로로 축 순서를 바꾼다. 배열 메서드 transpose에 새 축 번호 세 개를 순서대로 준다(.T는 축을 거꾸로 뒤집어 모양이 틀리게 나온다).
# 사용법: 배열.transpose(a, b, c)는 새 배열의 0, 1, 2번째 축을 원래 배열의 a, b, c번 축으로 채운다. 예: 모양 (4, 5, 6)인 배열에 .transpose(1, 2, 0)을 하면 (5, 6, 4).
rgb = color.transpose(2,0,1)
print("모양:", color.shape, "->", rgb.shape)
print("첫 채널(빨강) 값:", rgb[0, 0, 0])
print("0~1로 바꾼 최댓값:", round(float((rgb / 255).max()), 2))
