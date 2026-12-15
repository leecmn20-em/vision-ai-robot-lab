"""D3 t05 — H_MIN 후보마다 contour 수가 맞은 사진 수를 보고, 맞은 수가 가장 많은 구간의 가운데를 H_MIN으로 고른다. 2a_decide_hmin.py가 하는 계산이다.

실행: python t05_hmin_plateau.py
"""

# (H_MIN 후보 mm, contour 수가 놓은 물체 수와 같은 사진 수). 사진은 12장이다
table = [(2, 3), (3, 3), (4, 9), (5, 11),
         (6, 11), (7, 11), (8, 11),
         (9, 11), (10, 8), (11, 4)]

best = max(m for _, m in table)  # 맞은 사진 수의 최댓값
plateau = [h for h, m in table if m == best]  # 맞은 수가 최댓값인 H_MIN들
print(f"맞은 사진 수 최댓값: {best}장")
print(f"그 구간: {plateau[0]} ~ {plateau[-1]} mm")
# TODO(빈칸): 구간의 가운데 값을 구한다. 양 끝 값은 plateau[0], plateau[-1]이다.
mid = (plateau[0]+plateau[-1])/2
print(f"고른 H_MIN: {mid} mm")
