"""D2 t05 — 높이가 H_MIN보다 큰 칸만 흰색(255)으로 남긴다. 물체 칸은 255, 나머지는 0인 이 흑백 배열이 마스크다.

실행: python t05_mask.py
"""

import numpy as np

height = np.array([[0.3, 0.8, 0.2, 0.1, 0.4],
                   [0.5, 25.1, 24.8, 0.2, 7.2],  # 7.2: 튄 점
                   [0.1, 24.9, 25.2, 0.6, 0.3]], dtype=np.float32)
H_MIN = 5.0  # mm

# TODO(빈칸): 높이가 H_MIN보다 큰 칸은 255, 나머지는 0인 uint8 마스크를 만든다. 끝에 .astype(np.uint8)을 붙인다. 안 붙여도 여기서는 같은 출력이 나오지만, 3_find_objects.py에서 cv2.error가 난다.
# 사용법: (a > 3)은 True/False 배열이다. 배열.astype(np.uint8)은 True/False를 1/0으로 바꾼 uint8 배열이다. 예: ((a > 3) * 7).astype(np.uint8) → 3보다 큰 칸은 7, 나머지는 0
mask = ((height>H_MIN)*255).astype(np.uint8)
print(mask)
print("흰 칸:", int((mask > 0).sum()))
