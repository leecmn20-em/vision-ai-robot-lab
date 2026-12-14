"""D2 실습 2 — 바닥 depth에서 지금 depth를 빼 높이 맵을 만들고, 클릭한 점의 높이를 출력한다.

실행: python 2_height_map.py   (1_capture_pair.py를 먼저 실행한다)
연습: python 2_height_map.py sample   (카메라 없이. python 0_make_sample.py가 만든 captures/sample의 연습 영상을 쓰고, 결과도 captures/sample 폴더에 쓴다)
조작: 왼쪽 클릭 = 그 점의 높이 출력, q 또는 Esc = 종료
결과: captures/height_vis.png, captures/height_summary.json(바닥 노이즈 잰 값 포함), captures/clicks.csv (클릭할 때마다 한 줄씩 덧붙는다. 연습이면 captures/sample 폴더 안)
- 빈칸은 t03_where.py에서 채운 줄과 같다.
- 바닥 노이즈: 왼쪽·오른쪽 끝 네 곳의 21 x 21 칸 바닥의 |높이| 99백분위(잰 값)를 출력한다. 이 값이 H_MIN의 아래 끝이다.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from submit import RULER_HEIGHTS_MM

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제로 찍은 captures 파일은 건드리지 않는다
CAP = Path("captures/sample") if PRACTICE else Path("captures")
FLOOR_PATH = CAP / "floor_depth.tiff"
SCENE_PATH = CAP / "scene_depth.tiff"
CLICKS_PATH = CAP / "clicks.csv"
TOP_MIN_MM = 10.0  # 높이 맵 색 범위 위쪽 끝의 최솟값(mm). height_to_color 설명 참고
# 바닥 높이를 읽을 다섯 곳. 이름: (한글 이름, 세로 비율, 가로 비율). 1_capture_pair.py와 같은 자리다
FLOOR_POINTS = {"left_top": ("왼쪽 위", 0.35, 0.05), "right_top": ("오른쪽 위", 0.35, 0.95), "center": ("가운데", 0.5, 0.5),
                "left_bottom": ("왼쪽 아래", 0.65, 0.05), "right_bottom": ("오른쪽 아래", 0.65, 0.95)}


def make_height(floor: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """높이 맵(mm)과, 바닥·장면 둘 다 측정된 픽셀 표시(valid)를 돌려준다."""
    valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)
    # TODO(빈칸): valid인 칸은 floor - depth(바닥보다 가까운 만큼), 아닌 칸은 0. t03과 같다. np.where(조건, 참일 때 값, 거짓일 때 값)를 쓴다.
    # 사용법: np.where(조건, 참일 때 값, 거짓일 때 값) → 칸마다 골라 담은 배열. 예: np.where(x > 0, x * 2, -1)
    height = np.where(valid, floor-depth ,0).astype(np.float32)
    return height, valid


def height_to_color(height: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """높이 맵을 눈으로 볼 수 있게 바꾼다. 0 mm = 파랑, 높은 물체 = 빨강, 빈 픽셀 = 검정.

    색 범위 위쪽 끝은 최댓값이 아니라 잰 픽셀 높이의 99.9번째 백분위(가장 높은 0.1%를 뺀 값)다.
    물체 가장자리에서 튄 픽셀 몇 개가 최댓값이 되면 물체가 모두 파랑에 몰리기 때문이다.
    10 mm보다 작으면 10 mm로 둔다. 물체가 없을 때 바닥 노이즈(1 mm 안팎)가 온갖 색으로 보이지 않게 한다.
    """
    top = max(float(np.percentile(height[valid], 99.9)), TOP_MIN_MM) if valid.any() else TOP_MIN_MM
    scaled = (np.clip(height, 0, top) / top * 255).astype(np.uint8)
    vis = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def floor_patches(height: np.ndarray, valid: np.ndarray) -> dict[str, np.ndarray]:
    """바닥 다섯 곳의 21 x 21 칸 중 잰 픽셀의 높이(mm). 잰 픽셀이 없으면 빈 배열이다."""
    h, w = height.shape
    out = {}
    for key, (_, fv, fu) in FLOOR_POINTS.items():
        v, u = int(fv * (h - 1)), int(fu * (w - 1))
        rows, cols = slice(max(v - 10, 0), v + 11), slice(max(u - 10, 0), u + 11)
        out[key] = height[rows, cols][valid[rows, cols]]
    return out


def floor_heights(patches: dict[str, np.ndarray]) -> dict[str, float | None]:
    """바닥 다섯 곳의 높이(mm). 한 곳은 21 x 21 칸 중 잰 픽셀의 중앙값이고, 잰 픽셀이 없으면 None이다."""
    return {f"{key}_mm": float(np.median(p)) if p.size else None for key, p in patches.items()}


def floor_noise(patches: dict[str, np.ndarray]) -> float | None:
    """왼쪽·오른쪽 끝 네 곳 바닥 칸 높이의 절댓값 99번째 백분위(mm). 가운데는 물체가 놓일 수 있어 뺀다. 잰 픽셀이 없으면 None."""
    corners = [p for key, p in patches.items() if key != "center" and p.size]
    return float(np.percentile(np.abs(np.concatenate(corners)), 99)) if corners else None


def log_click(u: int, v: int, mm: float) -> None:
    """클릭한 점의 높이를 clicks.csv 끝에 덧붙인다."""
    new = not CLICKS_PATH.exists()
    with CLICKS_PATH.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["u_px", "v_px", "height_mm"])
        writer.writerow([u, v, round(mm, 2)])


def print_ruler_diff(clicked: list[float]) -> None:
    """이번에 클릭한 윗면 높이와 submit.py의 자로 잰 높이(RULER_HEIGHTS_MM)의 차이를 출력한다. 클릭한 순서가 물체 순서다. 5 mm보다 낮은 클릭(바닥)은 뺀다."""
    rulers = RULER_HEIGHTS_MM
    if not isinstance(rulers, (list, tuple)) or not all(isinstance(r, (int, float)) for r in rulers):
        print("submit.py의 RULER_HEIGHTS_MM에 자로 잰 높이를 넣고 다시 실행하면 클릭한 높이와의 차이를 출력한다.")
        return
    tops = [mm for mm in clicked if mm >= 5][-len(rulers):]  # 다시 클릭했으면 마지막 클릭을 쓴다
    print("클릭한 높이와 자로 잰 높이 (mm)")
    for i, (click, ruler) in enumerate(zip(tops, rulers)):
        print(f"  #{i} 높이 맵 {click:.1f}, 자 {ruler}, 오차 {click - ruler:+.1f}")
    if len(tops) < len(rulers):
        print(f"  물체 윗면 클릭이 {len(tops)}개입니다. 물체는 {len(rulers)}개입니다.")


def main() -> None:
    missing = [p for p in (FLOOR_PATH, SCENE_PATH) if not p.exists()]
    if missing:
        how = "python 0_make_sample.py를 먼저 실행하세요" if PRACTICE else "1_capture_pair.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 2_height_map.py sample로 연습합니다"
        raise SystemExit(f"{', '.join(p.as_posix() for p in missing)}가 없습니다. {how}. 터미널이 code/D2 폴더(cd code/D2)인지도 확인하세요.")
    floor = cv2.imread(str(FLOOR_PATH), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(SCENE_PATH), cv2.IMREAD_UNCHANGED)
    if floor is None or depth is None:
        raise SystemExit(f"{CAP.as_posix()} 폴더의 floor_depth.tiff, scene_depth.tiff를 읽지 못했습니다. 1_capture_pair.py(카메라) 또는 0_make_sample.py(연습 영상)를 다시 실행하세요.")
    if floor.shape != depth.shape:
        raise SystemExit(f"바닥 {floor.shape}와 장면 {depth.shape} 크기가 다릅니다. 강사에게 알려 주세요.")

    height, valid = make_height(floor, depth)
    print(f"가장 높은 점: {height.max():.1f} mm")
    patches = floor_patches(height, valid)
    floors = floor_heights(patches)
    print("바닥 높이 (mm, 0에 가까울수록 좋다)")
    for (name, _, _), mm in zip(FLOOR_POINTS.values(), floors.values()):
        print(f"  {name}: {'빈 픽셀' if mm is None else f'{round(mm, 1) + 0.0:.1f}'}")
    measured = floor_noise(patches)
    print("바닥 노이즈 (왼쪽·오른쪽 끝 네 곳 |높이|의 99%)")
    print(f"  잰 값: {'빈 픽셀' if measured is None else f'{measured:.2f} mm'} → H_MIN은 이보다 크게")
    (CAP / "height_summary.json").write_text(json.dumps({"max_height_mm": float(height.max()), "floor_height_mm": floors,
                                                         "floor_noise_p99_mm": measured}, indent=2))
    vis = height_to_color(height, valid)
    cv2.imwrite(str(CAP / "height_vis.png"), vis)
    clicked: list[float] = []

    def on_click(event, u, v, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if not valid[v, u]:
            print(f"u={u}, v={v}: 빈 픽셀")
            return
        print(f"u={u}, v={v}, 높이={height[v, u]:.1f} mm")
        log_click(u, v, float(height[v, u]))
        clicked.append(float(height[v, u]))
        cv2.circle(vis, (u, v), 5, (255, 255, 255), -1)
        cv2.putText(vis, f"{height[v, u]:.0f}mm", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.namedWindow("height", cv2.WINDOW_NORMAL)
    s = min(1000 / vis.shape[1], 640 / vis.shape[0])  # 창이 작게 뜨지 않게 화면에 맞춰 키운다
    cv2.resizeWindow("height", int(vis.shape[1] * s), int(vis.shape[0] * s))
    cv2.setMouseCallback("height", on_click)
    while True:
        cv2.imshow("height", vis)
        if cv2.waitKey(30) in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
    print_ruler_diff(clicked)


if __name__ == "__main__":
    main()
