"""D5 실습 3 더 해 보기 — 윗면 픽셀을 카메라 기준 3D 점(mm)으로 바꿔 평면 z = a·x + b·y + c를 맞추고, 윗면이 얼마나 기울었는지 본다.

윗면이 카메라를 똑바로 보지 않으면 Z는 윗면 안에서도 달라지고, 그리퍼가 내려갈 방향도 수직이 아니다. 평면의 기울기 (a, b)로 기울어진 각을 구하고, 잔차 RMS로 평면이 얼마나 잘 맞는지 본다.
같은 픽셀 아래 빈 작업대(floor_depth.tiff)에도 평면을 맞춰 「작업대 대비」 각을 낸다. 작업대 대비가 0°에 가까우면 물체 윗면은 작업대와 나란하다(물체가 평평하게 놓였다).
윗면 고르는 방법은 3c_top_surface.py와 같다(TOP_BAND_MM).
실행: python 3d_plane_tilt.py         (2_pick_target.py 빈칸 1, 2를 채운 뒤. captures의 장면. 내부 파라미터 intrinsics.json 필요)
연습: python 3d_plane_tilt.py sample  (captures/sample의 연습 장면. 연습 작업대는 카메라에 대해 일부러 기울였고(약 6°) 물체는 작업대에 평평하게 놓았다. 그래서 윗면 각은 작업대 각과 비슷하고 작업대 대비는 0°에 가깝다. 1° 안쪽으로 남는 값은 연습 작업대 depth를 평면이 아닌 식으로 만들었기 때문이다 [추정])
결과: 화면에 물체마다 윗면 기울기·작업대 기울기·작업대 대비·잔차 표, plane_tilt.csv(연습이면 captures/sample)
각도는 평면의 법선(수직선)이 카메라 축(Z)에서 벗어난 각이다. 좌우(°)는 오른쪽(+u)으로 갈수록 Z가 커지면 +, 상하(°)는 아래쪽(+v)으로 갈수록 Z가 커지면 +다.
"""

import csv
import importlib

import cv2
import numpy as np

from mm_tools import load_k, to_mm

top3c = importlib.import_module("3c_top_surface")  # 모델 물체 목록과 윗면 고르기를 그대로 쓴다
pick = top3c.pick
OUT_PATH = pick.OUT_DIR / "plane_tilt.csv"


def fit_plane(pts: np.ndarray) -> tuple[float, float, float]:
    """3D 점 (N × 3, mm)에 z = a·x + b·y + c를 최소제곱으로 맞춘다. (a, b, 잔차 RMS mm)."""
    design = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    coef = np.linalg.lstsq(design, pts[:, 2], rcond=None)[0]
    rms = float(np.sqrt(np.mean((design @ coef - pts[:, 2]) ** 2)))
    return float(coef[0]), float(coef[1]), rms


def points_mm(ys: np.ndarray, xs: np.ndarray, z: np.ndarray, k: dict) -> np.ndarray:
    """픽셀 (xs, ys)와 그 픽셀의 Z(mm)를 카메라 기준 3D 점 (N × 3)으로 바꾼다."""
    x, y = to_mm(xs.astype(np.float64), ys.astype(np.float64), z.astype(np.float64), k)
    return np.column_stack([x, y, z])


def tilt_deg(a: float, b: float) -> float:
    """기울기 (a, b)인 평면의 법선이 카메라 축에서 벗어난 각(°)."""
    return float(np.degrees(np.arctan(np.hypot(a, b))))


def between_deg(p: tuple[float, float], q: tuple[float, float]) -> float:
    """두 평면 법선 (a, b, -1) 사이의 각(°)."""
    n1, n2 = np.array([p[0], p[1], -1.0]), np.array([q[0], q[1], -1.0])
    return float(np.degrees(np.arccos(np.clip(n1 @ n2 / np.linalg.norm(n1) / np.linalg.norm(n2), -1, 1))))


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    floor = cv2.imread(str(pick.CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or floor is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 빈 작업대나 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    height = np.where(np.isfinite(floor) & np.isfinite(depth), floor - depth, np.nan)
    k = load_k(pick.PRACTICE)
    print("각도(°)는 평면 법선이 카메라 축에서 벗어난 각. 좌우·상하는 +u, +v 쪽으로 Z가 커질 때 +. 잔차 = 평면에서 점까지 Z 차이의 RMS")
    print(" #  클래스  높이(mm)  윗면(°)  좌우(°)  상하(°)  작업대(°)  작업대 대비(°)  윗면 잔차(mm)  점 수")
    rows = []
    for i, o in enumerate(top3c.scene_objects(depth, color)):
        ys, xs, _, _ = top3c.top_pixels(o, depth, height)
        top = fit_plane(points_mm(ys, xs, depth[ys, xs], k))
        under = fit_plane(points_mm(ys, xs, floor[ys, xs], k))  # 같은 픽셀 아래 빈 작업대
        h = float(np.median(height[ys, xs]))
        r = [i, o["label"], round(h, 1) + 0.0, round(tilt_deg(*top[:2]), 2), round(float(np.degrees(np.arctan(top[0]))), 2),
             round(float(np.degrees(np.arctan(top[1]))), 2), round(tilt_deg(*under[:2]), 2), round(between_deg(top[:2], under[:2]), 2), round(top[2], 3), ys.size]
        rows.append(r)
        print(f"{i:2d} {r[1]:6d} {r[2]:9.1f} {r[3]:8.2f} {r[4]:8.2f} {r[5]:8.2f} {r[6]:9.2f} {r[7]:14.2f} {r[8]:14.3f} {r[9]:6d}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "height_mm", "tilt_deg", "tilt_lr_deg", "tilt_ud_deg", "floor_tilt_deg", "vs_floor_deg", "rms_mm", "points"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
