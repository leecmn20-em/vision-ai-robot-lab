"""D8 실습 1 더 해 보기 — 경유점 도착 시각과 DO가 켜져 있는 구간을 그림(png)으로 그린다. 로봇도 DO도 움직이지 않는다.

실행: python 1a_do_timeline_png.py
- 1_pick_place.py와 같은 파일(../D6/base_target.json, offset.json, ../D7/place.json)로 같은 경로를 만들고, 시간만 계산한다
- 도착 시각 = 앞 경유점 도착 + (DO를 바꾼 뒤 기다림) + 거리 ÷ 속도 + 속도 ÷ 가속도 (t02와 같은 식). 1번 도착을 0 s로 둔다
- 위 줄은 경로 표 방식(거리 ÷ 속도 + 기다림), 아래 줄은 가속·감속 시간까지 더한 방식이다. 둘의 차이가 한눈에 보이게 그린다
- 저장: captures/do_timeline.png (글자는 영문·숫자만. cv2.putText가 한글을 못 그린다)
"""

import importlib
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

import gripper_io

pick = importlib.import_module("1_pick_place")  # 경로 만들기와 오프셋·놓을 곳 읽기를 그대로 쓴다
move_path, robot_io = pick.move_path, pick.robot_io

OUT = Path("captures/do_timeline.png")
W, H = 1000, 360  # 그림 크기 (px)
LEFT, RIGHT = 70, 30  # 좌우 여백 (px)
BLUE, GRAY, GREEN, BLACK = (200, 120, 40), (170, 170, 170), (80, 170, 60), (30, 30, 30)  # BGR


def arrivals(path: list[tuple], wait_s: float, accel: float) -> list[float]:
    """경유점 1~6번 도착 시각(s). accel이 0이면 가속·감속 시간을 뺀 경로 표 방식."""
    t, out = 0.0, [0.0]
    for n, ((_, before, _), (_, pose, speed)) in enumerate(itertools.pairwise(path), 2):
        dist = ((pose.x_mm - before.x_mm) ** 2 + (pose.y_mm - before.y_mm) ** 2 + (pose.z_mm - before.z_mm) ** 2) ** 0.5
        t += (wait_s if n - 1 in (pick.GRIP_AT, pick.RELEASE_AT) else 0.0) + dist / speed + (speed / accel if accel else 0.0)
        out.append(t)
    return out


def draw(arr: list[float], table: list[float], wait_s: float) -> np.ndarray:
    total = arr[-1] * 1.02
    canvas = np.full((H, W, 3), 255, np.uint8)

    def x_of(t: float) -> int:
        return int(LEFT + t / total * (W - LEFT - RIGHT))

    def label(text: str, x: int, y: int, scale: float = 0.5) -> None:
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 1)

    for row, (name, times, y) in enumerate((("table", table, 60), ("accel", arr, 140))):
        label(name, 5, y + 20)
        for n in range(1, len(times)):
            wait = wait_s if n in (pick.GRIP_AT, pick.RELEASE_AT) else 0.0
            if wait:  # DO를 바꾼 뒤 기다리는 구간
                cv2.rectangle(canvas, (x_of(times[n - 1]), y), (x_of(times[n - 1] + wait), y + 30), GRAY, -1)
            cv2.rectangle(canvas, (x_of(times[n - 1] + wait), y), (x_of(times[n]), y + 30), BLUE if n % 2 else (230, 170, 100), -1)
            label(str(n + 1), (x_of(times[n - 1] + wait) + x_of(times[n])) // 2 - 4, y + 21)
    do_on, do_off = arr[pick.GRIP_AT - 1], arr[pick.RELEASE_AT - 1]
    cv2.rectangle(canvas, (x_of(do_on), 220), (x_of(do_off), 250), GREEN, -1)
    label("DO on", 5, 240)
    label(f"{do_off - do_on:.1f} s", (x_of(do_on) + x_of(do_off)) // 2 - 20, 240)
    for t in (do_on, do_off):
        cv2.line(canvas, (x_of(t), 40), (x_of(t), 270), BLACK, 1)
    cv2.line(canvas, (LEFT, 290), (W - RIGHT, 290), BLACK, 1)
    for s in range(0, int(total) + 1, 10):
        cv2.line(canvas, (x_of(s), 290), (x_of(s), 298), BLACK, 1)
        label(str(s), x_of(s) - 8, 316)
    label("time from waypoint 1 (s)   blue = move to waypoint N, gray = wait after DO change", LEFT, 345)
    return canvas


def main() -> None:
    target = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place = move_path.read_json(pick.PLACE_PATH, "D7 폴더에서 0_make_sample.py를 먼저 실행하세요.")
    limits = robot_io.load_limits(move_path.ROBOT_PATH)
    kind = "연습 값" if target.get("practice") is not False else "실습실 값"
    target = move_path.apply_offset(target, pick.read_offset(False))
    place, _ = pick.choose_spot(place, target["name"])
    path = move_path.make_path(target, place, limits.tool_rotation_deg)
    wait_s = gripper_io.GRIP_WAIT_S
    arr, table = arrivals(path, wait_s, robot_io.ACCEL_MM_S2), arrivals(path, wait_s, 0.0)
    print(f"{kind} (base_target.json)  GRIP_WAIT_S {wait_s:g} s  가속도 {robot_io.ACCEL_MM_S2:g} mm/s²")
    print("경유점  도착(표 방식)  도착(가감속 포함)  이름")
    for n, ((name, _, _), a, t) in enumerate(zip(path, arr, table), 1):
        mark = "  ← DO 켬" if n == pick.GRIP_AT else "  ← DO 끔" if n == pick.RELEASE_AT else ""
        print(f"{n:>4}  {t:>10.1f} s  {a:>13.1f} s    {name}{mark}")
    on_table = table[pick.RELEASE_AT - 1] - table[pick.GRIP_AT - 1]
    on_accel = arr[pick.RELEASE_AT - 1] - arr[pick.GRIP_AT - 1]
    print(f"DO 켜진 시간: 표 방식 {on_table:.1f} s / 가감속 포함 {on_accel:.1f} s (차이 {on_accel - on_table:+.1f} s)")
    OUT.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(OUT), draw(arr, table, wait_s))
    print(f"저장: {OUT.as_posix()}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("인자 없이 실행하세요: python 1a_do_timeline_png.py")
    main()
