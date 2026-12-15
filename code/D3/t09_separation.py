"""D3 t09 — 두 클래스의 높이가 얼마나 떨어져 있는지 분리도 d로 잰다. 6_data_stats.py의 separation()이 하는 계산이다.

실행: python t09_separation.py
"""

import math

import numpy as np

box = [29.6, 30.1, 30.4, 29.9, 30.0]  # 상자 contour 높이 (mm)
plate = [10.8, 12.1, 13.0, 11.5, 12.6]  # 판 contour 높이 (mm)
lid = [13.2, 14.5, 12.4, 15.1, 13.8]  # 뚜껑 contour 높이 (mm)


def separation(a, b):
    sigma = math.sqrt((np.var(a) + np.var(b)) / 2)  # 두 클래스의 흩어진 정도를 합친 표준편차
    # TODO(빈칸): d = 두 평균의 차이 ÷ sigma. 어느 쪽이 높든 0보다 크게 나오도록 abs()로 감싼다.
    return np.abs((np.mean(a)-np.mean(b))/sigma)


print(f"상자 / 판: d = {separation(box, plate):.1f}")
print(f"판 / 뚜껑: d = {separation(plate, lid):.1f}")
print("상자 / 판은 30.9, 판 / 뚜껑은 2.1이 나오면 맞다. d가 3보다 작은 쌍은 높이만으로 못 가른다")
