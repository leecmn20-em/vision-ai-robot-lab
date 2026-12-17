"""D5 실습 3 더 해 보기 — 물체 양옆에 그리퍼 손가락 두 개를 그리고, 손가락 자리에 다른 물체가 있는지 depth로 본다.

target.json의 (u, v, Z, 각도)만으로는 손가락이 들어갈 틈이 있는지 모른다. 이웃 물체가 손가락 자리를 막으면 D8에서 집다가 부딪힌다.
손가락은 물체 중심에서 짧은 변 방향으로 양쪽에 둔다. 손가락 자리에 바닥보다 H_MIN 넘게 높은 픽셀이 있으면 「막힘」이다.
실행: python 3e_gripper_clear.py         (2_pick_target.py 빈칸 1, 2를 채운 뒤. captures의 장면. 카메라 없이 찍어 둔 장면을 쓴다)
연습: python 3e_gripper_clear.py sample  (captures/sample의 연습 장면)
결과: 화면에 물체마다 손가락 표, captures/gripper_clear.png (연습이면 captures/sample). 초록 = 비어 있음, 빨강 = 막힘, 굵은 선 = 목표 물체
"""

import importlib

import cv2
import numpy as np

from detector import detect, device, load_model
from mm_tools import load_k

pick = importlib.import_module("2_pick_target")  # python 3e_gripper_clear.py sample이면 captures/sample
find_objects = importlib.import_module("find_objects")  # 2_pick_target.py가 ../D3를 경로에 넣었다

# 그리퍼 값 (mm). D8에는 손가락 크기·벌림 값이 없다(DO로 켜고 끄기만 한다). 실제 그리퍼 규격으로 고친다.
FINGER_W_MM = 10.0  # [확인 필요] 손가락 두께 (물체 짧은 변 방향)
FINGER_D_MM = 20.0  # [확인 필요] 손가락 길이 (물체 긴 변 방향)
OPEN_MM = 60.0  # [확인 필요] 벌린 두 손가락 안쪽 면 사이 간격. 물체 짧은 변보다 커야 들어간다
OWN_MARGIN_MM = 3.0  # 물체 자신의 가장자리(옆면)가 손가락 자리에 걸쳐 막힘으로 세어지지 않게 윤곽에서 이만큼 더 뺀다
GREEN, RED = (0, 170, 0), (0, 0, 255)  # BGR


def finger_boxes(o: dict, px_per_mm: float) -> list[np.ndarray]:
    """손가락 사각형 둘의 꼭짓점 (4×2, px). 짧은 변 방향 양쪽에 둔다."""
    a = np.radians(o["angle"])  # 각도는 긴 변 방향이고 화면에서 +가 시계 방향이라 (cos, sin)이 긴 변 방향이다
    c, s = np.cos(a), np.sin(a)
    boxes = []
    for side in (-1, 1):
        mid = side * (OPEN_MM + FINGER_W_MM) / 2  # 손가락 중심의 짧은 변 방향 위치
        corners = []
        for dx, dy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            x, y = dx * FINGER_D_MM / 2, mid + dy * FINGER_W_MM / 2  # (긴 변 방향, 짧은 변 방향) 위치 mm
            corners.append((o["u"] + (x * c - y * s) * px_per_mm, o["v"] + (x * s + y * c) * px_per_mm))
        boxes.append(np.array(corners, np.float32))
    return boxes


def own_zone(o: dict, shape: tuple[int, int], px_per_mm: float) -> np.ndarray:
    """물체 윗면 윤곽 안쪽과 가장자리 OWN_MARGIN_MM를 합친 칸."""
    region = np.zeros(shape, np.uint8)
    cv2.drawContours(region, [o["contour"]], -1, 1, cv2.FILLED)
    r = round(OWN_MARGIN_MM * px_per_mm)
    return cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def check(box: np.ndarray, height: np.ndarray, own: np.ndarray) -> tuple[float, bool]:
    """(손가락 자리에서 가장 높은 곳 mm, 사진 밖으로 나갔는가). 사진 밖은 depth를 알 수 없다."""
    zone = np.zeros(height.shape, np.uint8)
    cv2.fillPoly(zone, [np.round(box).astype(np.int32)], 1)
    cut = float(zone.sum()) < 0.98 * cv2.contourArea(box)
    seen = (zone > 0) & ~own
    return (float(height[seen].max()) if seen.any() else 0.0), cut


def verdict(top: float, cut: bool) -> tuple[bool, str]:
    """(막혔는가, 화면에 쓸 글)."""
    if cut:
        return True, "사진 밖"
    blocked = top > find_objects.H_MIN
    return blocked, f"막힘 {top:5.1f} mm" if blocked else "비어 있음"


def draw(color: np.ndarray, objects: list[dict], results: list[list[bool]], target: dict | None) -> np.ndarray:
    out = color.copy()
    for i, (o, flags) in enumerate(zip(objects, results)):
        for box, blocked in zip(o["boxes"], flags):
            cv2.polylines(out, [np.round(box).astype(np.int32)], True, RED if blocked else GREEN, 7 if o is target else 3)
        cv2.putText(out, f"#{i}", (round(o["u"]) - 20, round(o["v"]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 5)
        cv2.putText(out, f"#{i}", (round(o["u"]) - 20, round(o["v"]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return out


def load_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    floor = cv2.imread(str(pick.CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or floor is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 빈 작업대나 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    return color, depth, floor


def main() -> None:
    color, depth, floor = load_scene()
    height = np.where(np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0), floor - depth, 0)
    k = load_k(pick.PRACTICE)
    dev = device()
    model = load_model(dev)[0]
    objects = []
    for mask, label, score in zip(*detect(model, color, dev)):
        o = pick.measure(mask, depth)
        if o is not None:  # 2_pick_target.py처럼 빼서 번호가 objects.csv와 같다
            o["label"], o["score"] = int(label), float(score)
            objects.append(o)
    target = pick.choose(objects)
    print(f"손가락 두께 {FINGER_W_MM:g} mm, 길이 {FINGER_D_MM:g} mm, 벌림 {OPEN_MM:g} mm  (* = 목표 물체)")
    print("  #  클래스  Z(mm)  짧은 변(mm)  손가락 A        손가락 B")
    results = []
    for i, o in enumerate(objects):
        px_per_mm = k["fx"] / o["z"]
        o["boxes"] = finger_boxes(o, px_per_mm)
        own = own_zone(o, height.shape, px_per_mm)
        checked = [verdict(*check(b, height, own)) for b in o["boxes"]]
        results.append([c[0] for c in checked])
        short_mm = min(cv2.minAreaRect(o["contour"])[1]) / px_per_mm
        wide = "  (벌림보다 넓음)" if short_mm >= OPEN_MM else ""
        print(f"{'*' if o is target else ' '}{i:2d} {o['label']:6d} {o['z']:7.1f} {short_mm:11.1f}  {checked[0][1]:<14} {checked[1][1]:<14}{wide}")
    path = pick.CAP / "gripper_clear.png"
    cv2.imwrite(str(path), draw(color, objects, results, target))
    print("저장:", path.as_posix())


if __name__ == "__main__":
    main()
