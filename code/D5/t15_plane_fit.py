"""D5 t15 — 3D 점에 평면 z = a·x + b·y + c를 최소제곱으로 맞추고, 기울어진 각(°)과 잔차를 구한다. 3d_plane_tilt.py와 같은 식이다.

실행: python t15_plane_fit.py
- 점 5개는 a = 0.10, b = 0.05, c = 330인 평면(윗면이 기울었다) 위에 잡았고, 마지막 점만 0.2 mm 어긋나게 했다.
- 기울어진 각 = 법선이 Z축에서 벗어난 각 = arctan(√(a² + b²))
"""

import numpy as np

# 카메라 기준 3D 점 (x, y, z) mm
pts = np.array([
    [-10.0, -10.0, 328.5],
    [10.0, -10.0, 330.5],
    [-10.0, 10.0, 329.5],
    [10.0, 10.0, 331.5],
    [0.0, 0.0, 330.2],
])
x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
# TODO(빈칸): z = a·x + b·y + c의 설계 행렬을 만든다. 열 셋: x, y, 모두 1인 열.
# 사용법: np.column_stack([열1, 열2, 열3])은 같은 길이의 열을 옆으로 붙여 N × 3 행렬을 만든다. 모두 1인 열은 np.ones(len(x))다. 예: np.column_stack([x, np.ones(len(x))])
design = ____
a, b, c = np.linalg.lstsq(design, z, rcond=None)[0]
rms = np.sqrt(np.mean((design @ np.array([a, b, c]) - z) ** 2))
print(f"a = {a:.3f}, b = {b:.3f}, c = {c:.1f} mm")
print(f"기울어진 각: {np.degrees(np.arctan(np.hypot(a, b))):.2f}°")
print(f"잔차 RMS: {rms:.3f} mm")
