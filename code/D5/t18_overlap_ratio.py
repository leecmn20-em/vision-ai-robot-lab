"""D5 t18 — 두 마스크의 겹침 비율(겹친 픽셀 ÷ 작은 마스크 픽셀)을 구한다. 1e_duplicates.py 빈칸과 같다.

실행: python t18_overlap_ratio.py
"""

import numpy as np

box = np.zeros((10, 10), bool)
box[2:8, 2:8] = True  # 상자 마스크 36칸
same = np.zeros((10, 10), bool)
same[3:7, 2:8] = True  # 같은 물체를 판으로도 찾은 마스크: 상자 안의 24칸
touch = np.zeros((10, 10), bool)
touch[2:8, 7:10] = True  # 오른쪽에 맞닿은 다른 물체: 상자와 한 줄(6칸)만 겹친다
apart = np.zeros((10, 10), bool)
apart[8:10, 8:10] = True  # 떨어진 물체
cases = {"같은 물체를 판으로도 찾음": same, "맞닿은 다른 물체": touch, "떨어진 물체": apart}


def overlap_ratio(a, b):
    smaller = min(int(a.sum()), int(b.sum()))
    if smaller == 0:
        return 0.0
    # TODO(빈칸): 두 마스크가 모두 True인 픽셀 수를 smaller로 나눈다.
    # 사용법: bool 배열 a & b는 둘 다 True인 칸만 True다. .sum()은 True 개수를 센다.
    return float(____)


for name, other in cases.items():
    r = overlap_ratio(box, other)
    print(f"{name}: 겹침 {r:.2f} →", "같은 물체(0.5 이상)" if r >= 0.5 else "다른 물체")
