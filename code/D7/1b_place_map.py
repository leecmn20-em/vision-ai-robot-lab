"""D7 실습 1 더 해 보기 — 놓을 곳 후보 지도. 놓을 곳 X, Y를 10 mm 칸으로 훑어 어느 칸이 이동 전 검사를 통과하고 어느 칸이 왜 거부되는지 칠한다.

로봇을 움직이지 않는다. 2_move_path.py의 값(SAFE_Z_MM, DOWN_MM, SAME_SPOT_MM …)과 D6 robot_io.check_pose()를 그대로 쓰므로 빈칸을 채우지 않아도 돈다.
실행: python 1b_place_map.py        place.json 공통 놓을 곳의 윗면 Z로 (연습이면 연습 파일, 실습실이면 우리 조 파일)
      python 1b_place_map.py 5      놓을 곳 윗면 Z를 5 mm로 바꿔 본다. 같은 X, Y라도 높이가 거부 이유가 된다
필요: ../D6/robot.json, ../D6/base_target.json, place.json
결과: 화면에 거부 이유별 칸 수와 놓을 곳 후보 판정, captures/place_map.png (위에서 본 지도. 위쪽이 +X, 왼쪽이 +Y)
이 지도에 없는 것: 로봇 팔이 그 자리에 닿는지는 check_pose()가 보지 않는다. 작업 범위는 X, Y, Z 각각의 상자 모양 범위일 뿐이다
"""

import importlib
import math
import sys
from pathlib import Path

import cv2
import numpy as np

move_path = importlib.import_module("2_move_path")
robot_io = move_path.robot_io

STEP_MM = 10  # 칸 크기
MARGIN_MM = 100  # 작업 범위 바깥으로 더 그리는 폭
CELL_PX = 6
PAD = 56  # 그림 둘레 여백(눈금 글자 자리)
# 거부 이유 → 그림 색(BGR). 글자는 한글을 못 그려서 영문 이름을 쓴다
REASONS = {
    "통과": ("ok", (96, 175, 76)),
    "같은 자리": ("same spot", (0, 140, 255)),
    "작업 범위 밖": ("outside workspace", (110, 110, 110)),
    "최저 허용 높이": ("Z too low", (60, 60, 220)),
    "속도": ("speed limit", (200, 120, 40)),
    "제한 시간": ("timeout", (30, 200, 230)),
}


def verdict(limits, target: dict, x: float, y: float, z_top: float) -> str:
    """놓을 곳을 (x, y)에 두면 2_move_path.py가 무엇이라 하는지. 2_move_path.py와 같은 순서로 같은 검사를 한다."""
    if math.dist((target["x_mm"], target["y_mm"]), (x, y)) < move_path.SAME_SPOT_MM:
        return "같은 자리"
    for z in (move_path.SAFE_Z_MM, z_top + move_path.DOWN_MM):  # 4번 놓을 곳 위, 5번 놓는 높이
        try:
            robot_io.check_pose(limits, robot_io.Pose(x, y, z, limits.tool_rotation_deg), move_path.NEAR_MM_S)
        except robot_io.SafetyError as e:
            text = str(e)
            return "최저 허용 높이" if "최저" in text else "작업 범위 밖" if "작업 범위" in text else "속도"
    gap = math.dist((target["x_mm"], target["y_mm"]), (x, y))  # 4번 구간은 SAFE_Z에서 수평으로 간다
    return "제한 시간" if gap / move_path.TRAVEL_MM_S > limits.timeout_s else "통과"


def draw(grid: list[list[str]], spots: dict, target: dict, x_top: float, y_left: float) -> np.ndarray:
    rows, cols = len(grid), len(grid[0])
    img = np.full((rows * CELL_PX + 2 * PAD, cols * CELL_PX + 2 * PAD, 3), 255, np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:  # 위쪽이 +X, 왼쪽이 +Y
        return round(PAD + (y_left - y) / STEP_MM * CELL_PX), round(PAD + (x_top - x) / STEP_MM * CELL_PX)

    for r, row in enumerate(grid):
        for c, reason in enumerate(row):
            top_left = (PAD + c * CELL_PX, PAD + r * CELL_PX)
            cv2.rectangle(img, top_left, (top_left[0] + CELL_PX - 1, top_left[1] + CELL_PX - 1), REASONS[reason][1], -1)
    for value in range(math.ceil((x_top - rows * STEP_MM) / 100) * 100, int(x_top) + 1, 100):  # X 눈금 100 mm
        cv2.putText(img, f"X{value}", (4, px(value, y_left)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    for value in range(math.ceil((y_left - cols * STEP_MM) / 100) * 100, int(y_left) + 1, 100):  # Y 눈금
        cv2.putText(img, f"Y{value}", (px(x_top, value)[0] - 14, PAD - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.circle(img, px(target["x_mm"], target["y_mm"]), 5, (255, 0, 0), -1)  # 물체(집을 자리)
    cv2.putText(img, "object", (px(target["x_mm"], target["y_mm"])[0] + 8, px(target["x_mm"], target["y_mm"])[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
    labels: dict[tuple[float, float], list[str]] = {}
    for n, xy in enumerate(spots.values()):  # 번호는 화면 출력의 「놓을 곳 후보」 줄과 같다. 같은 자리의 후보는 한 표시에 번호를 모은다
        labels.setdefault(xy, []).append(str(n))
    for (x, y), numbers in labels.items():
        cv2.drawMarker(img, px(x, y), (255, 255, 255), cv2.MARKER_DIAMOND, 14, 2)
        cv2.putText(img, ",".join(numbers), (px(x, y)[0] + 9, px(x, y)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    for i, (label, color) in enumerate(REASONS.values()):  # 색 설명
        x0, y0 = PAD + (i % 3) * 170, img.shape[0] - 40 + (i // 3) * 16  # 3개씩 두 줄
        cv2.rectangle(img, (x0, y0), (x0 + 10, y0 + 10), color, -1)
        cv2.putText(img, label, (x0 + 14, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    return img


def main() -> None:
    target = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place = move_path.read_json(move_path.PLACE_PATH, "연습이면 0_make_sample.py, 실습실이면 1_save_place.py를 먼저 실행하세요.")
    limits = robot_io.load_limits(move_path.ROBOT_PATH)
    z_top = float(sys.argv[1]) if len(sys.argv) > 1 else place["z_mm"]
    (x_low, x_high), (y_low, y_high) = limits.workspace_mm[0], limits.workspace_mm[1]
    x_top, y_left = x_high + MARGIN_MM, y_high + MARGIN_MM
    rows = int((x_high - x_low + 2 * MARGIN_MM) / STEP_MM)
    cols = int((y_high - y_low + 2 * MARGIN_MM) / STEP_MM)
    grid = [[verdict(limits, target, x_top - (r + 0.5) * STEP_MM, y_left - (c + 0.5) * STEP_MM, z_top) for c in range(cols)] for r in range(rows)]

    print(f"물체 X {target['x_mm']:.1f}  Y {target['y_mm']:.1f} mm. 놓을 곳 윗면 Z {z_top:.1f} mm → 놓는 높이(5번) Z {z_top + move_path.DOWN_MM:.1f} mm")
    print(f"작업 범위 X {x_low:.0f}~{x_high:.0f}  Y {y_low:.0f}~{y_high:.0f} mm, 최저 허용 높이 {limits.z_min_mm:.0f} mm, 같은 자리 {move_path.SAME_SPOT_MM:.0f} mm")
    total = rows * cols
    print(f"{STEP_MM} mm 칸 {total}개 (작업 범위 둘레 {MARGIN_MM} mm 포함)")
    for reason in REASONS:
        n = sum(row.count(reason) for row in grid)
        print(f"  {reason}: {n}칸 ({100 * n / total:4.1f}%)")
    spots = {"공통": (place["x_mm"], place["y_mm"])}
    spots.update({name: (s["x_mm"], s["y_mm"]) for name, s in (place.get("by_class") or {}).items()})
    for n, (name, (x, y)) in enumerate(spots.items()):
        print(f"놓을 곳 후보 {n} {name}: X {x:.1f}  Y {y:.1f} → {verdict(limits, target, x, y, z_top)}")
    Path("captures").mkdir(exist_ok=True)
    cv2.imwrite("captures/place_map.png", draw(grid, spots, target, x_top, y_left))
    print("저장: captures/place_map.png")


if __name__ == "__main__":
    main()
