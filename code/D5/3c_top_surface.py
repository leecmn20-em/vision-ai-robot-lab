"""D5 실습 3 더 해 보기 — 마스크에서 옆면을 빼고 윗면만 골라, 마스크 중심과 윗면 중심이 얼마나 다른지 본다.

사진 가운데에서 먼 물체는 윗면 둘레의 옆면이 같이 찍혀 마스크가 윗면보다 커진다. 마스크 중심(target.json의 u, v)은 옆면 쪽으로 밀리고, 그 값으로 집으면 그리퍼가 그만큼 빗나간다.
윗면은 바닥에서 가장 높은 면이므로 높이(바닥 depth − 장면 depth)가 가장 큰 쪽의 TOP_BAND_MM 안에 있는 픽셀만 윗면으로 본다.
Z가 아니라 높이를 쓰는 이유: 바닥이 카메라에 대해 기울어 있으면(연습 장면은 약 6°) 평평한 윗면도 Z가 몇 mm 달라져 Z 띠에서 잘린다.
실행: python 3c_top_surface.py         (2_pick_target.py 빈칸 1, 2를 채운 뒤. captures의 장면. 내부 파라미터 intrinsics.json 필요)
연습: python 3c_top_surface.py sample  (captures/sample의 연습 장면. 연습 depth는 옆면이 빈 픽셀이라 이 띠가 고르는 픽셀은 depth가 있는 픽셀과 같다. 옆면에 depth가 찍히는 실제 장면에서 띠가 일한다)
결과: 화면에 물체마다 마스크 중심, 윗면 중심, 차이 표, top_surface.csv(연습이면 captures/sample)
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model
from mm_tools import load_k, to_mm

pick = importlib.import_module("2_pick_target")  # python 3c_top_surface.py sample이면 captures/sample
TOP_BAND_MM = 3.0  # 윗면 높이에서 이만큼 안을 윗면으로 본다. 높이 계산의 depth 흔들림(바닥 한 번, 장면 한 번, 연습은 0.02 mm씩)보다 크고, 옆면과 바닥(높이 약 20 mm 이상 아래)은 거의 안 든다
OUT_PATH = pick.OUT_DIR / "top_surface.csv"


def scene_objects(depth: np.ndarray, color: np.ndarray) -> list[dict]:
    """2_pick_target.py처럼 모델이 찾은 물체를 measure()로 잰 목록. 번호가 objects.csv와 같다."""
    dev = device()
    model, _ = load_model(dev)
    masks, labels, _ = detect(model, color, dev)
    objects = []
    for mask, label in zip(masks, labels):
        o = pick.measure(mask, depth)
        if o is not None:
            o["label"] = int(label)
            objects.append(o)
    return objects


def top_pixels(o: dict, depth: np.ndarray, height: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """마스크 조각 안에서 윗면 픽셀의 (행 번호, 열 번호), 윗면 Z(중앙값), 띠 밖이라 뺀 픽셀 수."""
    region = np.zeros(depth.shape, np.uint8)
    cv2.drawContours(region, [o["contour"]], -1, 1, cv2.FILLED)
    valid = (region > 0) & np.isfinite(depth) & (depth > 0) & np.isfinite(height)
    h_top = float(np.percentile(height[valid], 95))  # 최댓값 대신 95% 값: 튀는 픽셀 하나에 윗면 높이가 끌려가지 않게
    top = valid & (height >= h_top - TOP_BAND_MM)
    ys, xs = np.nonzero(top)
    return ys, xs, float(np.median(depth[top])), int(valid.sum() - top.sum())


def top_rect(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float, float]:
    """윗면 픽셀을 감싼 가장 작은 회전 사각형의 중심 (u, v)와 긴 변 각도. 번들거려 빈 픽셀이 안에 있어도 바깥 모양만 쓴다."""
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (u, v), (w, h), angle = cv2.minAreaRect(cv2.convexHull(pts))
    return u, v, pick.long_side_angle(w, h, angle)


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    floor = cv2.imread(str(pick.CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if floor is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 빈 작업대(floor_depth.tiff)가 없습니다. 1_capture_scene.py를 먼저 실행하세요.")
    height = np.where(np.isfinite(floor) & np.isfinite(depth), floor - depth, np.nan)
    k = load_k(pick.PRACTICE)
    print(f"윗면 = 마스크 안에서 가장 높은 면에서 {TOP_BAND_MM:g} mm 안의 픽셀. 차이 = 윗면 중심 − 마스크 중심 (mm는 윗면 Z에서 환산)")
    print(" #  클래스  윗면Z   윗면(%)  뺀(px) 가운데에서(px)  마스크 u,v      윗면 u,v        차이(px)  차이(mm)  각도차(°)")
    rows = []
    for i, o in enumerate(scene_objects(depth, color)):
        ys, xs, z_top, cut = top_pixels(o, depth, height)
        u, v, angle = top_rect(ys, xs)
        dpx = float(np.hypot(u - o["u"], v - o["v"]))
        mx, my = to_mm(o["u"], o["v"], z_top, k)
        tx, ty = to_mm(u, v, z_top, k)
        dmm = float(np.hypot(tx - mx, ty - my))
        dang = (angle - o["angle"] + 90) % 180 - 90
        share = 100 * ys.size / (ys.size + cut)  # depth가 있는 픽셀 중 윗면 몫
        edge = float(np.hypot(o["u"] - k["cx"], o["v"] - k["cy"]))  # 사진 가운데에서 먼 물체일수록 옆면이 많이 보인다
        rows.append([i, o["label"], round(z_top, 1), round(share, 1), cut, round(edge), round(o["u"], 1), round(o["v"], 1), round(u, 1), round(v, 1), round(dpx, 1), round(dmm, 2), round(dang, 1)])
        print(f"{i:2d} {o['label']:6d} {z_top:7.1f} {share:8.1f} {cut:7d} {edge:13.0f}  {o['u']:6.1f},{o['v']:6.1f}  {u:6.1f},{v:6.1f} {dpx:9.1f} {dmm:9.2f} {dang:10.1f}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "z_top", "top_pct", "cut_px", "from_center_px", "mask_u", "mask_v", "top_u", "top_v", "diff_px", "diff_mm", "diff_angle_deg"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
