"""D4 t16 — 사진 밝기를 1.5배 한다. 5b_shift_test.py의 scale_brightness()와 같은 줄.

실행: python t16_brightness.py
"""

import numpy as np

color = np.array([40, 120, 200], np.uint8)  # 어두운 픽셀, 중간 픽셀, 밝은 픽셀
raw = color.astype(np.int32) * 3 // 2  # 1.5배: 60, 180, 300
wrong = raw.astype(np.uint8)  # uint8은 0~255만 담는다. 300은 256을 뺀 44가 된다

# TODO(빈칸): raw에서 0보다 작은 값은 0으로, 255보다 큰 값은 255로 자른다.
# 사용법: np.clip(배열, 아래, 위)는 범위 밖 값을 끝값으로 바꾼다. 예: np.clip(np.array([-5, 10, 300]), 0, 255)는 [0, 10, 255].
bright = ____.astype(np.uint8)
print("원래:", color.tolist())
print("자르지 않음:", wrong.tolist(), " 밝은 픽셀이 어두워졌다")
print("자름:", bright.tolist())
