"""D1 t11 — 화면의 점 (u, v)의 depth를 배열에서 꺼낸다.

실행: python t11_pick.py
"""

import numpy as np

depth = np.array([[401, 402, 403, 404, 405],
                  [411, 412, 413, 414, 415],
                  [421, 422, 423, 424, 425]], dtype=np.float32)
u, v = 4, 1  # 가로 4, 세로 1인 점. OpenCV 클릭은 (u, v) 순서로 준다


def depth_at(depth, u, v):  # 클릭한 점 (u, v)의 depth를 돌려준다
    # TODO(빈칸): 점의 depth를 꺼내는 식을 쓴다. 배열은 [세로, 가로] 순서다.
    return depth[v,u]


z = depth_at(depth, u, v)
print("Z:", z)  # 415.0이 나오면 맞다

try:
    print("depth[u, v]:", depth[u, v])
except IndexError as e:
    print("depth[u, v]로 읽으면 오류:", e)
