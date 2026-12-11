"""D1 8_outlier_filter — 점군의 물체 둘레에 이상치(동떨어진 점)를 일부러 섞고, SOR와 ROR가 섞은 점을 얼마나 지우고 원래 점을 얼마나 잃는지 센다.

실행: python 8_outlier_filter.py   (captures/cloud_off.ply, 없으면 captures/cloud.ply. 실습 5, 실습 2에서 3_depth_to_ply.py가 만든 파일. 카메라 없이 된다)
연습: python 8_outlier_filter.py sample   (python 0_make_sample.py, python 3_depth_to_ply.py sample을 먼저 실행해 만든 captures/sample/cloud.ply)
결과: 방법별 지운 이상치·잃은 원래 점·걸린 시간 표, open3d 창(남은 점 회색, 지운 점 빨강, q로 닫으면 다음 방법), 수치 captures/outlier_filter.json
      연습이면 captures/sample/outlier_filter.json
- SOR(Statistical Outlier Removal): 이웃 점까지의 평균 거리가 전체 평균보다 표준편차의 몇 배 넘게 멀면 지운다. 점이 드문 곳은 모두 지운다.
- ROR(Radius Outlier Removal): 반지름 안의 이웃 점이 정한 개수보다 적으면 지운다. 가장자리의 원래 점도 이웃이 적어 지워질 수 있다.
- 두 함수는 (남긴 점군, 남긴 점 번호 리스트)를 돌려준다. 지운 점은 번호가 리스트에 없는 점이다.
- 빈칸 1은 t22_outlier.py와 같은 SOR 호출, 빈칸 2는 ROR 호출이다.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 빈칸 1은 t22_outlier.py의 SOR 줄과 같습니다.")

SOR_NEIGHBORS = 20  # 점마다 보는 이웃 수. 키우면 판정이 안정되지만 느려진다
SOR_STD = 2.0  # 평균 거리가 전체 평균보다 표준편차의 몇 배 넘게 멀면 지운다. 줄이면 더 많이 지운다
ROR_RADIUS_MM = 0.5  # 이웃을 세는 반지름(mm). 줄이면 가장자리의 원래 점을 더 많이 잃는다
ROR_POINTS = 8  # 반지름 안에 이 수보다 이웃이 적으면 지운다
OUTLIER_RATIO = 0.01  # 원래 점 수의 몇 %를 이상치로 섞을지
NEAR_MM = (5.0, 30.0)  # 물체 표면에서 카메라 쪽 또는 뒤쪽으로 띄우는 거리 범위(mm)
OBJECT_ABOVE_MM = 5.0  # 바닥 깊이(점 깊이의 중앙값)보다 이만큼 카메라 쪽인 점을 물체 점으로 본다
SEED = 0  # 섞는 자리를 항상 같게 하려고 고정한 값

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"
OUT_DIR = Path("captures/sample") if PRACTICE else Path("captures")


def find_cloud():
    """읽을 점군 파일 경로를 고른다."""
    names = ["cloud.ply"] if PRACTICE else ["cloud_off.ply", "cloud.ply"]
    for name in names:
        if (OUT_DIR / name).exists():
            return OUT_DIR / name
    hint = "python 0_make_sample.py, python 3_depth_to_ply.py sample을 먼저 실행하세요." if PRACTICE else "실습 5에서 python 3_depth_to_ply.py smoothing=off로 만든 파일입니다."
    raise SystemExit(f"{OUT_DIR.as_posix()}에 {' 또는 '.join(names)}가 없습니다. {hint} 터미널이 code/D1 폴더인지도 확인하세요.")


def add_outliers(points):
    """물체 표면 근처에 이상치를 섞어 (전체 점, 원래 점 수)를 돌려준다.

    실제 이상치는 반사나 물체 가장자리에서 depth를 잘못 잰 픽셀이라 물체 둘레에 생긴다.
    그래서 물체 점을 골라, 카메라에서 그 점으로 가는 선을 따라 NEAR_MM만큼 앞이나 뒤로 옮긴다.
    """
    rng = np.random.default_rng(SEED)
    count = max(1, round(len(points) * OUTLIER_RATIO))
    floor_z = np.median(points[:, 2])  # 점 대부분이 바닥이라 중앙값이 바닥 깊이에 가깝다
    objects = points[points[:, 2] < floor_z - OBJECT_ABOVE_MM]
    if len(objects) == 0:
        objects = points  # 물체가 없는 장면이면 아무 점이나 고른다
    base = objects[rng.integers(0, len(objects), count)]
    ray = base / np.linalg.norm(base, axis=1, keepdims=True)  # 카메라(원점)에서 그 점으로 가는 방향
    shift = rng.uniform(*NEAR_MM, count) * rng.choice([-1.0, 1.0], count)  # 음수면 카메라 쪽, 양수면 뒤쪽
    fliers = base + ray * shift[:, None] + rng.normal(0.0, 1.0, (count, 3))  # 옆으로도 1 mm 정도 흩뜨린다
    return np.vstack([points, fliers]), len(points)


def run_sor(cloud):
    """SOR를 걸어 남긴 점 번호를 돌려준다."""
    # TODO(빈칸 1): remove_statistical_outlier(이웃 수, 표준편차 배수). t22와 같다
    _, kept = cloud.remove_statistical_outlier(nb_neighbors=SOR_NEIGHBORS, std_ratio=SOR_STD)
    return kept


def run_ror(cloud):
    """ROR를 걸어 남긴 점 번호를 돌려준다."""
    # TODO(빈칸 2): remove_radius_outlier(이웃 최소 개수, 반지름). 위쪽 상수 ROR_POINTS, ROR_RADIUS_MM을 쓴다
    _, kept = cloud.remove_radius_outlier(nb_points=ROR_POINTS, radius=ROR_RADIUS_MM)
    return kept


def show(points, kept, title):
    """남은 점은 회색, 지운 점은 빨강으로 한 창에 보여 준다."""
    colors = np.full((len(points), 3), 0.6)
    gone = np.ones(len(points), dtype=bool)
    gone[kept] = False
    colors[gone] = (1.0, 0.0, 0.0)
    view = o3d.geometry.PointCloud()
    view.points = o3d.utility.Vector3dVector(points)
    view.colors = o3d.utility.Vector3dVector(colors)
    o3d.visualization.draw_geometries([view], window_name=title)


def main() -> None:
    path = find_cloud()
    original = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    points, n_original = add_outliers(original)
    n_fliers = len(points) - n_original
    print(f"{path.as_posix()}: 원래 점 {n_original:,}개, 섞은 이상치 {n_fliers:,}개 ({OUTLIER_RATIO:.0%}, 시드 {SEED})")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)

    results = {}
    print(f"{'방법':<26}{'지운 이상치':>14}{'잃은 원래 점':>14}{'걸린 시간':>10}")
    for name, run in (("SOR", run_sor), ("ROR", run_ror)):
        start = time.perf_counter()
        kept = np.asarray(run(cloud), dtype=int)
        seconds = time.perf_counter() - start
        gone = np.ones(len(points), dtype=bool)
        gone[kept] = False
        removed_fliers = int(gone[n_original:].sum())
        lost = int(gone[:n_original].sum())
        results[name] = {"removed_outliers": removed_fliers, "lost_original": lost, "seconds": round(seconds, 2), "kept": kept}
        label = f"SOR ({SOR_NEIGHBORS}, {SOR_STD})" if name == "SOR" else f"ROR ({ROR_RADIUS_MM} mm, {ROR_POINTS})"
        print(f"{label:<26}{f'{removed_fliers:,}/{n_fliers:,}':>14}{lost:>14,}{seconds:>9.2f}초")

    summary = {"cloud": path.as_posix(), "original": n_original, "outliers": n_fliers, "seed": SEED,
               "sor": {"neighbors": SOR_NEIGHBORS, "std": SOR_STD}, "ror": {"radius_mm": ROR_RADIUS_MM, "points": ROR_POINTS}}
    for name, r in results.items():
        summary[name.lower()] = {**summary[name.lower()], **{k: v for k, v in r.items() if k != "kept"}}
    (OUT_DIR / "outlier_filter.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("저장:", (OUT_DIR / "outlier_filter.json").resolve())

    print("open3d 창: 회색 = 남긴 점, 빨강 = 지운 점. q로 닫으면 다음 방법이 뜬다")
    for name, r in results.items():
        show(points, r["kept"], f"{name}: 회색 남김, 빨강 지움")


if __name__ == "__main__":
    main()
