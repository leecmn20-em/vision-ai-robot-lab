"""D1 t02 — 영역을 잘라 칠한다. 슬라이스 a:b는 a부터 b 바로 앞까지다.

실행: python t02_slice.py
"""

import numpy as np

img = np.zeros((4, 5), dtype=np.uint8)
paint = img.copy()  # 복사본에 칠한다. 원본은 그대로 둔다

# TODO(빈칸): 세로 1~2줄, 가로 2~3칸을 255로 칠한다. 번호는 0부터 세고 끝 번호(2, 3)도 칠한다. a:b의 b에는 끝 번호 + 1을 쓴다.
paint[1:3,2:4] = 255
print(paint)
print("칠한 칸 수:", (paint == 255).sum())
print("원본은 그대로인가:", img.max() == 0)
