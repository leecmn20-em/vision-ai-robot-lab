"""D7 실습 2 더 해 보기 — 경로 표의 경유점 6개를 위에서와 옆에서 그려 보고, 경유점마다 가장 가까운 한계까지 몇 mm 남았는지 읽는다.

경로 표(2_move_path.py가 출력하는 숫자)를 그림과 맞춰 보는 용도다. 실습 5의 손으로 그리는 옆모습 그림을 대신하지 않는다.
로봇을 움직이지 않는다. 2_move_path.py의 make_path(), apply_offset(), choose_place()를 그대로 불러 같은 경로를 만든다.
실행: python 2c_path_view.py            (빈칸 4곳을 채운 2_move_path.py가 있어야 한다. 연습이면 연습 파일, 실습실이면 우리 조 파일)
      python 2c_path_view.py nooffset   D6 보정을 빼고 그린다
      python 2c_path_view.py as 원통    연습 전용. 물체 이름을 바꿔 그 클래스의 놓을 곳 경로를 그린다
필요: ../D6/robot.json, ../D6/base_target.json, place.json (../D6/offset.json이 있으면 보정을 더한다)
결과: 화면에 경유점별 여유 표, captures/path_view.png (왼쪽 위에서 본 그림: 위쪽이 +X, 왼쪽이 +Y / 오른쪽 옆에서 본 그림: 오른쪽이 +X, 위쪽이 +Z)
홈 포즈에서 1번까지는 직선으로 그리고, 6번에서 홈 포즈로 돌아오는 관절 이동은 곡선이라 그리지 않는다
"""

import importlib
import itertools
import math
import sys
from pathlib import Path

import cv2
import numpy as np

move_path = importlib.import_module("2_move_path")
robot_io = move_path.robot_io

S = 0.6  # 칸/mm
PAD = 50
BLUE, RED, GREEN, GRAY, ORANGE = (200, 80, 0), (0, 0, 255), (60, 160, 60), (130, 130, 130), (0, 140, 255)


def margin(limits, pose) -> tuple[float, str]:
    """경유점에서 가장 가까운 한계까지의 거리(mm)와 그 한계 이름."""
    (x_low, x_high), (y_low, y_high), (z_low, z_high) = limits.workspace_mm
    z_low = max(z_low, limits.z_min_mm)
    return min(
        (pose.x_mm - x_low, "X 하한"), (x_high - pose.x_mm, "X 상한"),
        (pose.y_mm - y_low, "Y 하한"), (y_high - pose.y_mm, "Y 상한"),
        (pose.z_mm - z_low, "Z 최저 허용 높이"), (z_high - pose.z_mm, "Z 상한"),
    )


def group(path: list[tuple], key) -> dict[tuple, list[str]]:
    """같은 자리에 찍히는 경유점은 번호를 모은다 (1,3처럼)."""
    spots: dict[tuple, list[str]] = {}
    for n, (_, pose, _) in enumerate(path, 1):
        spots.setdefault(key(pose), []).append(str(n))
    return spots


def top_view(img, limits, path, raw, places, home) -> None:
    (x_low, x_high), (y_low, y_high) = limits.workspace_mm[0], limits.workspace_mm[1]

    def px(x: float, y: float) -> tuple[int, int]:  # 위쪽이 +X, 왼쪽이 +Y (t14)
        return round(PAD + (y_high - y) * S), round(PAD + (x_high - x) * S)

    cv2.rectangle(img, px(x_high, y_high), px(x_low, y_low), GRAY, 1)
    cv2.putText(img, "top view (up=+X, left=+Y)", (PAD, PAD - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.circle(img, px(raw["x_mm"], raw["y_mm"]), round(move_path.SAME_SPOT_MM * S), ORANGE, 1)  # 같은 자리 검사 반지름
    for x, y in places.values():
        cv2.drawMarker(img, px(x, y), GRAY, cv2.MARKER_DIAMOND, 12, 1)
    if home is not None:
        cv2.putText(img, "H", (px(home.x_mm, home.y_mm)[0] - 5, px(home.x_mm, home.y_mm)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 2)
        cv2.line(img, px(home.x_mm, home.y_mm), px(path[0][1].x_mm, path[0][1].y_mm), GRAY, 1)
    cv2.polylines(img, [np.array([px(p.x_mm, p.y_mm) for _, p, _ in path], np.int32)], False, BLUE, 2)
    for (x, y), numbers in group(path, lambda p: (p.x_mm, p.y_mm)).items():
        cv2.circle(img, px(x, y), 4, RED, -1)
        cv2.putText(img, ",".join(numbers), (px(x, y)[0] + 8, px(x, y)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)


def side_view(img, limits, path, raw, place, home, left: int) -> None:
    (x_low, x_high), (_, _), (_, z_high) = limits.workspace_mm
    z_axis = z_high  # 그림 위쪽 끝 Z. Z 0 mm가 아래쪽 끝

    def px(x: float, z: float) -> tuple[int, int]:  # 오른쪽이 +X, 위쪽이 +Z. 옆에서 보면 Y는 겹친다
        return round(left + (x - x_low) * S), round(PAD + (z_axis - z) * S)

    cv2.putText(img, "side view (right=+X, up=+Z)", (left, PAD - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.rectangle(img, px(x_low, z_high), px(x_high, 0), GRAY, 1)
    for z, color, text in ((limits.z_min_mm, RED, f"Z min {limits.z_min_mm:.0f}"), (move_path.SAFE_Z_MM, BLUE, f"SAFE_Z {move_path.SAFE_Z_MM:.0f}")):
        cv2.line(img, px(x_low, z), px(x_high, z), color, 1)
        cv2.putText(img, text, (px(x_low, z)[0] + 4, px(x_low, z)[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    for spot in (raw, place):  # 윗면 높이(받침 위) 표시
        cv2.line(img, px(spot["x_mm"] - 25, spot["z_mm"]), px(spot["x_mm"] + 25, spot["z_mm"]), ORANGE, 3)
    if home is not None:
        cv2.putText(img, "H", (px(home.x_mm, home.z_mm)[0] - 5, px(home.x_mm, home.z_mm)[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 2)
        cv2.line(img, px(home.x_mm, home.z_mm), px(path[0][1].x_mm, path[0][1].z_mm), GRAY, 1)
    for (_, a, _), (_, b, _) in itertools.pairwise(path):  # 내려가는 선과 올라오는 선이 겹치지 않게 내려가는 쪽을 왼쪽으로 3칸 옮겨 그린다
        shift = -3 if b.z_mm < a.z_mm else 3
        cv2.arrowedLine(img, (px(a.x_mm, a.z_mm)[0] + shift, px(a.x_mm, a.z_mm)[1]), (px(b.x_mm, b.z_mm)[0] + shift, px(b.x_mm, b.z_mm)[1]), BLUE, 2, tipLength=0.06)
    for (x, z), numbers in group(path, lambda p: (p.x_mm, p.z_mm)).items():
        cv2.circle(img, px(x, z), 4, RED, -1)
        cv2.putText(img, ",".join(numbers), (px(x, z)[0] + 10, px(x, z)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)


def main() -> None:
    args = sys.argv[1:]
    nooffset = "nooffset" in args
    name = args[args.index("as") + 1] if "as" in args else None
    raw = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place_all = move_path.read_json(move_path.PLACE_PATH, "연습이면 0_make_sample.py, 실습실이면 1_save_place.py를 먼저 실행하세요.")
    limits = robot_io.load_limits(move_path.ROBOT_PATH)
    target = move_path.apply_offset(raw, move_path.load_offset(False, nooffset))
    place = move_path.choose_place(place_all, name or raw["name"])
    path = move_path.make_path(target, place, limits.tool_rotation_deg)
    places = {"공통": (place_all["x_mm"], place_all["y_mm"])} | {n: (s["x_mm"], s["y_mm"]) for n, s in (place_all.get("by_class") or {}).items()}

    (x_low, x_high), (y_low, y_high), (_, z_high) = limits.workspace_mm
    top_w, side_w = round((y_high - y_low) * S), round((x_high - x_low) * S)
    img = np.full((round(max(x_high - x_low, z_high) * S) + 2 * PAD, top_w + side_w + 3 * PAD, 3), 255, np.uint8)
    top_view(img, limits, path, raw, places, limits.home_pose)
    side_view(img, limits, path, raw, place, limits.home_pose, 2 * PAD + top_w)
    Path("captures").mkdir(exist_ok=True)
    cv2.imwrite("captures/path_view.png", img)

    print("경유점  이름            X      Y      Z (mm)   가장 가까운 한계        여유(mm)")
    rows = [(n, step, pose, *margin(limits, pose)) for n, (step, pose, _) in enumerate(path, 1)]
    for n, step, pose, gap, which in rows:
        print(f"{n}      {step:10s} {pose.x_mm:7.1f} {pose.y_mm:7.1f} {pose.z_mm:7.1f}   {which:14s} {gap:9.1f}")
    n, step, _, gap, which = min(rows, key=lambda r: r[3])
    print(f"여유가 가장 작은 경유점: {n} {step} — {which}까지 {gap:.1f} mm")
    low = limits.z_min_mm - raw["z_mm"]
    print(f"2번 높이 = 물체 윗면 Z {raw['z_mm']:.1f} + DOWN_MM {move_path.DOWN_MM:.1f}. DOWN_MM이 {low:.1f} mm보다 작아지면 2번이 최저 허용 높이 {limits.z_min_mm:.0f} mm 아래가 된다")
    home, first = limits.home_pose, path[0][1]
    if home is None:
        print("홈 포즈가 아직 저장되지 않았다(D6 1_save_home.py). 홈 표시와 직선은 그리지 않았다")
    else:
        print(f"홈 포즈 → 1번 직선 거리 {math.dist((home.x_mm, home.y_mm, home.z_mm), (first.x_mm, first.y_mm, first.z_mm)):.1f} mm")
    print("저장: captures/path_view.png")


if __name__ == "__main__":
    main()
