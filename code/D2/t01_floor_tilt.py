"""D2 t01 — 바닥이 기울어 있으면 depth 기준값(문턱) 하나로는 물체만 고르지 못한다.

실행: python t01_floor_tilt.py
"""

import numpy as np

# 카메라가 비스듬히 보면 바닥 depth가 자리마다 다르다. 왼쪽 위 342 mm에서 오른쪽 아래 372 mm까지 30 mm 달라진다
# 물체 두 칸은 높이 20 mm라서 그 자리 바닥보다 20 mm 가깝다: (1, 2)칸은 바닥 360 − 20, (2, 3)칸은 바닥 372 − 20
# 바닥이 달라지는 폭(30 mm)이 물체 높이(20 mm)보다 크다
depth = np.array([
    [342, 348, 354, 360],
    [348, 354, 340, 366],
    [354, 360, 366, 352]])
obj = np.zeros((3, 4), bool)
obj[1, 2] = obj[2, 3] = True  # 진짜 물체 칸
# TODO(빈칸): 기준값(문턱) THRESH(mm)를 정한다. 349를 넣어 실행하고, 값을 바꿔 다시 실행해 본다.
THRESH = 349  # mm. 이보다 가까우면 물체로 본다
near = depth < THRESH
print(near)
print("물체 칸:", near[obj].sum(), "/ 2")
print("바닥을 물체로 본 칸:", near[~obj].sum())
# 330~379 mm를 1 mm씩 모두 해 본다. depth가 정수라서 이것이 모든 THRESH를 해 본 것과 같다
ok = [t for t in range(330, 380)
      if ((depth < t) == obj).all()]
print("물체만 고르는 THRESH:", ok or "없다")
