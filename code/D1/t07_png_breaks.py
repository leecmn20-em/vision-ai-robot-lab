"""D1 t07 — depth를 8비트 영상(PNG)으로 저장하면 mm 값이 깨진다.

실행: python t07_png_breaks.py
결과: captures/t07.png
"""

from pathlib import Path

import cv2
import numpy as np

depth = np.array([[100.0, 255.0, 412.3, 520.8]], dtype=np.float32)
Path("captures").mkdir(exist_ok=True)
# TODO(빈칸): 8비트 정수형으로 바꿔 저장한다. numpy의 8비트 정수형 이름은 np.uint8이다.
cv2.imwrite("captures/t07.png", depth.astype(np.uint8))
back = cv2.imread("captures/t07.png", cv2.IMREAD_UNCHANGED)
print("저장 전:", depth)

print("다시 읽은 자료형:", back.dtype)
print("다시 읽은 값:", back)
print("차이 (mm):", depth - back)  # 255를 넘는 값은 크게 틀린다. 틀린 값은 컴퓨터마다 다를 수 있다
