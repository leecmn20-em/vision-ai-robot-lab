"""D2 t13 — 높이 맵으로 잰 값과 자로 잰 값의 오차를 mm로 센다. 부호를 지키고 평균 절대 오차를 구한다.

실행: python t13_error_stats.py
"""

import numpy as np

measured = [24.6, 41.3, 14.4, 7.9]  # 높이 맵으로 잰 높이 (mm)
reference = [25.0, 40.0, 15.0, 8.0]  # 자로 잰 높이 (mm)

errors = []
for m, r in zip(measured, reference):
    # TODO(빈칸): 오차 = 높이 맵으로 잰 값 − 자로 잰 값 (mm). 부호를 남긴다.
    errors.append(m-r)
print("오차(mm):", [round(e, 1) for e in errors])
print("평균 절대 오차:", round(float(np.mean(np.abs(errors))), 2), "mm")
print("평균 오차(부호 있음):", round(float(np.mean(errors)), 2), "mm")
