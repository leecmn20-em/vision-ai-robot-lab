"""D5 실습 1 더 해 보기 — 장면의 depth 빈 픽셀이 물체 위, 물체 둘레(왼쪽·오른쪽), 사진 가장자리, 나머지 바닥 중 어디에 몰렸는지 센다.

빈 픽셀이 물체 위에 많으면 Z를 구할 픽셀이 줄고, 물체 둘레에 많으면 물체 모양(contour)이 깎인다.
실행: python 1b_missing_where.py          (1_capture_scene.py로 빈 작업대와 장면을 찍은 뒤. captures의 장면)
      python 1b_missing_where.py 이름     (7_keep_scene.py로 보관한 scenes/이름/의 장면. 빈 작업대는 captures의 것을 쓴다)
연습: 끝에 sample을 붙인다 (python 1b_missing_where.py sample, python 1b_missing_where.py 연습_기준 sample)
물체 자리: D3 find_objects.py(조 값 H_MIN, MIN_AREA 그대로)가 찾은 depth contour. 모델은 쓰지 않는다.
결과: 화면에 구역 표, captures/missing_where.png(연습이면 captures/sample) — 빈 픽셀을 구역 색으로 칠한다
  물체 위 빨강 · 둘레 오른쪽(+u) 주황 · 둘레 왼쪽 노랑 · 가장자리 파랑 · 나머지 바닥 회색
"""

import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "../D3")  # D3 폴더의 find_objects.py를 가져온다
find_objects = importlib.import_module("find_objects")

RING_PX = 80  # 물체 contour 바깥 이 폭(px, 약 16 mm)을 둘레로 본다. 높이 45 mm 물체의 그림자 띠(높이의 0.35배)까지 들어간다
BORDER_PX = 20  # 사진 테두리 이 폭(px)을 가장자리로 본다
COLORS = {"물체 위": (0, 0, 255), "둘레 오른쪽(+u)": (0, 140, 255), "둘레 왼쪽(-u)": (0, 230, 255), "가장자리": (255, 120, 0), "나머지 바닥": (160, 160, 160)}  # BGR


def read(path: Path, flags: int) -> np.ndarray | None:
    """한글 폴더 이름(scenes/연습_기준)도 읽는다. cv2.imread는 한글 경로를 못 읽는다."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags) if path.exists() else None


def zones(objects: list[dict], shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """구역 이름 → bool 마스크. 구역끼리 겹치지 않는다 (물체 위 > 둘레 > 가장자리 > 바닥 순으로 먼저 차지한다)."""
    on = np.zeros(shape, np.uint8)
    right, left = np.zeros(shape, bool), np.zeros(shape, bool)
    cols = np.arange(shape[1])[None, :]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_PX + 1, 2 * RING_PX + 1))
    for o in objects:
        one = np.zeros(shape, np.uint8)
        cv2.drawContours(one, [o["contour"]], -1, 1, cv2.FILLED)
        ring = cv2.dilate(one, kernel) > 0
        right |= ring & (cols >= o["u"])
        left |= ring & (cols < o["u"])
        on |= one
    on_b = on > 0
    right &= ~on_b
    left &= ~on_b & ~right
    border = np.zeros(shape, bool)
    border[:BORDER_PX, :] = border[-BORDER_PX:, :] = border[:, :BORDER_PX] = border[:, -BORDER_PX:] = True
    border &= ~(on_b | right | left)
    rest = ~(on_b | right | left | border)
    return {"물체 위": on_b, "둘레 오른쪽(+u)": right, "둘레 왼쪽(-u)": left, "가장자리": border, "나머지 바닥": rest}


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "sample"]
    cap = Path("captures/sample") if "sample" in sys.argv[1:] else Path("captures")
    src = Path("scenes") / args[0] if args else cap
    floor = read(cap / "floor_depth.tiff", cv2.IMREAD_UNCHANGED)
    depth = read(src / "scene_depth.tiff", cv2.IMREAD_UNCHANGED)
    color = read(src / "scene_color.png", cv2.IMREAD_COLOR)
    if floor is None or depth is None or color is None:
        raise SystemExit(f"{cap.as_posix()}의 floor_depth.tiff나 {src.as_posix()}의 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")

    objects, _ = find_objects.find_objects(floor, depth)
    empty = ~(np.isfinite(depth) & (depth > 0))
    parts = zones(objects, depth.shape)
    total = int(empty.sum())
    print(f"장면: {src.as_posix()}  depth contour {len(objects)}개  빈 픽셀 {total}개 ({100 * total / empty.size:.1f}%)")
    print("구역               픽셀 수   그중 빈 픽셀(%)   전체 빈 픽셀 중 몫(%)")
    out = (color * 0.4).astype(np.uint8)  # 어둡게 깔고 빈 픽셀만 색칠한다
    for name, zone in parts.items():
        n, e = int(zone.sum()), int((zone & empty).sum())
        print(f"{name:14s} {n:10d} {100 * e / max(n, 1):14.1f} {100 * e / max(total, 1):20.1f}")
        out[zone & empty] = COLORS[name]
    for o in objects:
        cv2.drawContours(out, [o["contour"]], -1, (255, 255, 255), 2)
    path = cap / "missing_where.png"
    cv2.imwrite(str(path), out)
    print("저장:", path.as_posix())


if __name__ == "__main__":
    main()
