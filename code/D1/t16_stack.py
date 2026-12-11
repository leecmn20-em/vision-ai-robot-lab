"""D1 t16 — depth map 여러 장을 한 배열로 쌓는다.

실행: python t16_stack.py
"""

import numpy as np

frames = [np.full((2, 3), 500 + i, np.float32) for i in range(5)]  # 2×3 영상 5장
print("한 장:", frames[0].shape)

# TODO(빈칸): 5장을 한 배열로 쌓는다(np.stack). 첫 번째 축이 장 번호가 된다.
stack = np.stack(frames)
print("쌓은 뒤:", stack.shape)
print("v=0, u=0 점의 5장 값:", stack[:, 0, 0])
