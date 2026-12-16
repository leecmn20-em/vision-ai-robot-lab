"""D5 실습 2 더 해 보기 — 같은 마스크에서 Z를 평균, 중앙값, 마스크를 줄이거나 넓힌 중앙값으로 구해 비교한다.

마스크가 물체 밖 바닥까지 번지면 바닥 depth(더 먼 값)가 섞인다. 평균은 섞인 만큼 끌려가고, 중앙값은 섞인 픽셀이 절반을 넘기 전까지 거의 그대로다.
넓힌 마스크는 마스크가 바닥까지 번진 경우를 일부러 만든 것이다.
실행: python 2b_z_methods.py         (2_pick_target.py 빈칸 1을 채운 뒤. captures의 장면)
연습: python 2b_z_methods.py sample  (captures/sample의 연습 장면)
결과: 화면에 물체마다 Z 표, z_methods.csv(연습이면 captures/sample). 바닥(%)은 마스크 안에서 바닥보다 H_MIN 넘게 높지 않은 픽셀의 비율
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # python 2b_z_methods.py sample이면 captures/sample
find_objects = importlib.import_module("find_objects")  # 2_pick_target.py가 ../D3를 경로에 넣었다
GROW_PX = 15  # 마스크를 줄이고 넓히는 폭(px, 약 3 mm)
OUT_PATH = pick.OUT_DIR / "z_methods.csv"


def median_in(depth: np.ndarray, zone: np.ndarray) -> float:
    vals = depth[zone & np.isfinite(depth) & (depth > 0)]
    return float(np.median(vals)) if vals.size else float("nan")


def row(o: dict, depth: np.ndarray, height: np.ndarray) -> list[float]:
    """[평균, 중앙값, 줄인 마스크 중앙값, 넓힌 마스크 중앙값, 넓힌 마스크의 평균, 바닥(%)]."""
    region = np.zeros(depth.shape, np.uint8)
    cv2.drawContours(region, [o["contour"]], -1, 1, cv2.FILLED)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW_PX + 1, 2 * GROW_PX + 1))
    inside, small, big = region > 0, cv2.erode(region, kernel) > 0, cv2.dilate(region, kernel) > 0
    valid = np.isfinite(depth) & (depth > 0)
    floorish = inside & valid & (height <= find_objects.H_MIN)
    return [
        float(depth[inside & valid].mean()),
        median_in(depth, inside),
        median_in(depth, small),
        median_in(depth, big),
        float(depth[big & valid].mean()),
        100 * float(floorish.sum()) / max(int((inside & valid).sum()), 1),
    ]


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    floor = cv2.imread(str(pick.CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or floor is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 빈 작업대나 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    height = np.where(np.isfinite(floor) & np.isfinite(depth), floor - depth, 0)
    dev = device()
    model, _ = load_model(dev)
    masks, labels, _ = detect(model, color, dev)
    print(f"Z(mm). 줄임·넓힘 = 마스크를 {GROW_PX} px 줄이거나 넓힌 것")
    print(" #  클래스    평균  중앙값  줄임 중앙값  넓힘 중앙값  넓힘 평균  바닥(%)")
    rows = []
    for mask, label in zip(masks, labels):
        o = pick.measure(mask, depth)
        if o is None:  # 2_pick_target.py처럼 빼서 번호가 objects.csv와 같다
            continue
        i, r = len(rows), row(o, depth, height)
        rows.append([i, int(label)] + [round(x, 1) for x in r])
        print(f"{i:2d} {int(label):6d} {r[0]:7.1f} {r[1]:7.1f} {r[2]:12.1f} {r[3]:12.1f} {r[4]:10.1f} {r[5]:8.1f}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "mean", "median", "median_small", "median_big", "mean_big", "floor_pct"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
