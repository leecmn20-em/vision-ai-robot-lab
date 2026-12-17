"""D5 실습 2 더 해 보기 — 물체마다 (u, v, Z)를 카메라 기준 X, Y, Z(mm)로 바꾸고, Z나 fx가 틀리면 X, Y가 얼마나 움직이는지 본다.

D6는 이 X, Y, Z를 로봇 좌표로 바꾼다. 사진 가운데(cx, cy)에서 먼 물체일수록 같은 Z·fx 오차가 X, Y를 더 많이 옮기므로 입력 오차를 미리 가늠해 둔다.
(4_mm_error.py는 줄자와 비교한 실측 오차, t09·t12는 px → mm 길이 변환이다. 이 파일은 물체 위치의 3D 좌표와 오차가 커지는 방향만 본다.)
실행: python 2d_cam_xyz.py         (2_pick_target.py 빈칸 1을 채운 뒤. captures의 장면, intrinsics.json 필요)
연습: python 2d_cam_xyz.py sample  (captures/sample의 연습 장면과 연습 내부 파라미터)
결과: 화면에 물체 표(가운데에서 먼 순), cam_xyz.csv(연습이면 captures/sample)
- 가운데 거리 = (u, v)와 (cx, cy) 사이 거리(px)
- Z+1 mm = Z가 1 mm 크게 잰 경우 (X, Y)가 옮겨 가는 거리(mm). fx, fy +1% = 초점거리가 1% 크게 잡힌 경우 옮겨 가는 거리(mm)
"""

import csv
import importlib
import math

import cv2

from detector import detect, device, load_model
from mm_tools import load_k, to_mm

pick = importlib.import_module("2_pick_target")
OUT_PATH = pick.OUT_DIR / "cam_xyz.csv"
FOCAL_ERR = 1.01  # 초점거리가 1% 크게 잡힌 경우


def shift(u: float, v: float, z: float, k: dict, dz: float, kf: dict) -> float:
    """내부 파라미터를 k에서 kf로, Z를 z에서 z + dz로 바꿨을 때 (X, Y)가 옮겨 가는 거리(mm)."""
    x0, y0 = to_mm(u, v, z, k)
    x1, y1 = to_mm(u, v, z + dz, kf)
    return math.hypot(x1 - x0, y1 - y0)


def row(o: dict, k: dict) -> list[float]:
    """[u, v, X, Y, Z, 가운데 거리, Z+1 mm 이동, fx·fy +1% 이동]."""
    u, v, z = o["u"], o["v"], o["z"]
    x, y = to_mm(u, v, z, k)
    big = {**k, "fx": k["fx"] * FOCAL_ERR, "fy": k["fy"] * FOCAL_ERR}
    return [u, v, x, y, z, math.hypot(u - k["cx"], v - k["cy"]), shift(u, v, z, k, 1.0, k), shift(u, v, z, k, 0.0, big)]


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    k = load_k(pick.PRACTICE)
    dev = device()
    model, _ = load_model(dev)
    masks, labels, _ = detect(model, color, dev)
    rows = []
    for mask, label in zip(masks, labels):
        o = pick.measure(mask, depth)
        if o is not None:  # 2_pick_target.py처럼 빼서 번호가 objects.csv와 같다
            rows.append([len(rows), int(label)] + row(o, k))
    rows.sort(key=lambda r: r[7])  # 가운데에서 먼 순서로 보면 오차가 커지는 것이 한눈에 보인다
    print(f"내부 파라미터: fx {k['fx']:.1f}  fy {k['fy']:.1f}  cx {k['cx']:.1f}  cy {k['cy']:.1f} px")
    print(" #  클래스       u       v    X(mm)    Y(mm)    Z(mm)  가운데 거리(px)  Z+1 mm(mm)  fx·fy+1%(mm)")
    for r in rows:
        print(f"{r[0]:2d} {r[1]:6d} {r[2]:7.1f} {r[3]:7.1f} {r[4]:8.1f} {r[5]:8.1f} {r[6]:8.1f} {r[7]:15.0f} {r[8]:11.3f} {r[9]:13.2f}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "u", "v", "x_mm", "y_mm", "z_mm", "center_px", "shift_z1_mm", "shift_f1pct_mm"])
        w.writerows([[r[0], r[1]] + [round(x, 3) for x in r[2:]] for r in rows])
    if len(rows) >= 2:
        near, far = rows[0], rows[-1]
        print(f"가운데에 가장 가까운 #{near[0]}: Z+1 mm → {near[8]:.3f} mm, fx·fy+1% → {near[9]:.2f} mm")
        print(f"가운데에서 가장 먼 #{far[0]}: Z+1 mm → {far[8]:.3f} mm, fx·fy+1% → {far[9]:.2f} mm")
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
