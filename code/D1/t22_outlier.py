"""D1 t22 — 점군에서 공중에 뜬 점(이상치)을 통계적 이상치 제거(SOR)로 지운다.

실행: python t22_outlier.py
- SOR(Statistical Outlier Removal): 점마다 가장 가까운 이웃 몇 개까지의 평균 거리를 구하고, 그 거리가 전체 평균보다 표준편차의 몇 배 넘게 멀면 이상치로 본다.
- remove_statistical_outlier(이웃 수, 표준편차 배수)는 (남긴 점군, 남긴 점 번호 리스트)를 돌려준다. 지운 점은 번호가 리스트에 없는 점이다.
- 이상치는 마지막 5개를 일부러 섞었다. 섞은 번호를 알고 있어서 몇 개를 지웠고 원래 점을 몇 개 잃었는지 정확히 센다.
"""

from pathlib import Path

import numpy as np
import open3d as o3d

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요.")

# 2 mm 간격 격자 10×10점(깊이 500 mm)과, 그 위 공중에 뜬 점 5개
gx, gy = np.meshgrid(np.arange(10) * 2.0, np.arange(10) * 2.0)
plane = np.stack([gx.ravel(), gy.ravel(), np.full(100, 500.0)], axis=1)
fliers = np.array([[5, 5, 450], [12, 3, 430], [3, 14, 470], [16, 16, 420], [9, 9, 480]], dtype=float)
points = np.vstack([plane, fliers])  # 번호 0~99는 원래 점, 100~104는 섞은 이상치

cloud = o3d.geometry.PointCloud()
cloud.points = o3d.utility.Vector3dVector(points)
# TODO(빈칸): SOR를 건다. 이웃 5개, 표준편차 배수 1.0. 돌려주는 두 값 중 남긴 점 번호를 kept에 받는다
_, kept = cloud.remove_statistical_outlier(nb_neighbors=5, std_ratio=1.0)

removed = set(range(len(points))) - set(kept)
fliers_removed = sum(i >= 100 for i in removed)
lost = sum(i < 100 for i in removed)
print("전체 점:", len(points), " 남긴 점:", len(kept))
print("섞은 이상치 5개 중 지운 것:", fliers_removed)
print("잃은 원래 점:", lost)
