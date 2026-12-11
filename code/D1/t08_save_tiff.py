"""D1 t08 — depth map을 TIFF로 저장하고 값 그대로 다시 읽는다.

실행: python t08_save_tiff.py
결과: captures/t08.tiff
"""

from pathlib import Path

import cv2
import numpy as np

depth = np.array([[412.3, np.nan],
                  [520.8, 519.6]], dtype=np.float32)
Path("captures").mkdir(exist_ok=True)
cv2.imwrite("captures/t08.tiff", depth)  # TIFF는 float32를 그대로 담는다

plain = cv2.imread("captures/t08.tiff")  # 옵션 없이 읽으면 8비트 컬러로 읽으려 한다. 결과는 OpenCV 빌드마다 다르다
print("옵션 없이 읽음:", "읽지 못함 (None)" if plain is None else (plain.dtype, plain.shape))

# TODO(빈칸): 저장한 값을 바꾸지 않고 그대로 읽는 옵션을 넣는다. t07_png_breaks.py 16행에서 다시 읽을 때 쓴 옵션과 같다.
back = cv2.imread("captures/t08.tiff", cv2.IMREAD_UNCHANGED)
print("그대로 읽음:", back.dtype, back.shape)
print("값이 같은가:", np.array_equal(depth, back, equal_nan=True))  # True가 나오면 맞다
