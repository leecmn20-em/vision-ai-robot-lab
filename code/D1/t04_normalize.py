"""D1 t04 — depth(mm)를 화면에 그릴 수 있는 0~255로 바꾼다.

실행: python t04_normalize.py
"""

import numpy as np

NEAR, FAR = 300.0, 600.0  # 표시 범위 (mm). NANO-GL 측정 거리
depth = np.array([[250.0, 300.0, 450.0, 600.0, 700.0]], dtype=np.float32)

# TODO(빈칸): NEAR는 0, FAR는 255가 되게 비례식으로 바꾼다. 범위 밖은 np.clip이 0~255로 자른다.
scaled = np.clip((depth-NEAR)*255/(FAR-NEAR), 0, 255)
gray = scaled.astype(np.uint8)
print(gray)
