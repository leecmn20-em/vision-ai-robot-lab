"""D7 실습 2 더 해 보기 — 속도를 바꿔 가며 경로 예상 시간과 제한 시간 검사를 본다. 구간마다 걸리는 속도의 하한(거리 ÷ timeout_s)과, 가속·감속 시간을 넣으면 검사가 놓치는 구간이 있는지 확인한다.

로봇을 움직이지 않는다. 2_move_path.py의 make_path(), segment_seconds(), check_path()를 그대로 불러 TRAVEL_MM_S와 NEAR_MM_S를 같은 값으로 바꿔 가며 돌린다. 값 파일과 2_move_path.py는 고치지 않는다.
실행: python 2b_speed_sweep.py       (빈칸 4곳을 채운 2_move_path.py가 있어야 한다. 연습이면 연습 파일, 실습실이면 우리 조 파일)
필요: ../D6/robot.json, ../D6/base_target.json, place.json (../D6/offset.json이 있으면 보정을 더한다)
결과: 화면에 구간별 한계 속도 표와 속도별 표, captures/speed_sweep.png (속도별 구간 시간 곡선과 제한 시간 선)
가속·감속: 가속도 ACCEL_MM_S2는 연습용 가정값이다. 실습실 로봇의 값이 아니다. t13_ramp_seconds.py와 같은 식이다
"""

import importlib
import itertools
import math
import re
from pathlib import Path

import cv2
import numpy as np

move_path = importlib.import_module("2_move_path")
robot_io = move_path.robot_io

SPEEDS_MM_S = (20.0, 10.0, 7.0, 6.6, 6.5, 5.0, 3.0, 2.0)
ACCEL_MM_S2 = 10.0  # 가정: 가속도. 올리는 데 v/A 초, 줄이는 데 v/A 초가 든다(t13)


def ramp_seconds(distance: float, v: float, a: float) -> float:
    """가속·감속 시간까지 넣은 구간 시간(s). 거리가 v²/a보다 짧으면 v까지 못 올린다."""
    return distance / v + v / a if distance >= v * v / a else 2 * math.sqrt(distance / a)


def distances(path: list[tuple]) -> list[float]:
    """2~6번 구간 거리(mm). 앞 경유점에서 이 경유점까지."""
    return [math.dist((b.x_mm, b.y_mm, b.z_mm), (p.x_mm, p.y_mm, p.z_mm)) for (_, b, _), (_, p, _) in itertools.pairwise(path)]


def build_path(speed: float, target: dict, place: dict, limits) -> list[tuple]:
    move_path.TRAVEL_MM_S = move_path.NEAR_MM_S = speed  # make_path()가 이 값을 읽는다
    return move_path.make_path(target, place, limits.tool_rotation_deg)


def line(img, points: list[tuple[int, int]], color, dashed: bool = False) -> None:
    for i, (a, b) in enumerate(itertools.pairwise(points)):
        if not dashed or i % 2 == 0:
            cv2.line(img, a, b, color, 2)


def plot(spec: dict[str, tuple[float, tuple]], timeout: float, a: float) -> None:
    """spec: 이름 → (거리 mm, 색). 실선은 거리 ÷ 속도, 점선은 가속·감속 포함."""
    w, h, left, bottom, top = 720, 420, 60, 50, 20
    v_max, t_max = 22.0, 120.0
    img = np.full((h, w, 3), 255, np.uint8)

    def px(v: float, t: float) -> tuple[int, int]:
        return round(left + v / v_max * (w - left - 20)), round(h - bottom - min(t, t_max) / t_max * (h - bottom - top))

    for v in range(0, 23, 2):
        cv2.putText(img, str(v), (px(v, 0)[0] - 6, h - bottom + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    for t in range(0, 121, 20):
        cv2.putText(img, str(t), (left - 36, px(0, t)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.line(img, (left, px(0, t)[1]), (w - 20, px(0, t)[1]), (225, 225, 225), 1)
    cv2.putText(img, "speed (mm/s)", (w // 2 - 40, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "segment time (s)", (left, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.line(img, px(0, timeout), px(v_max, timeout), (0, 0, 255), 2)
    cv2.putText(img, f"timeout {timeout:.0f} s", (px(16, timeout)[0], px(0, timeout)[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    speeds = [0.5 + 0.25 * i for i in range(int((v_max - 0.5) / 0.25) + 1)]
    for k, (name, (distance, color)) in enumerate(spec.items()):
        line(img, [px(v, distance / v) for v in speeds], color)
        line(img, [px(v, ramp_seconds(distance, v, a)) for v in speeds], color, dashed=True)
        cv2.putText(img, f"{name} {distance:.0f} mm", (330, top + 20 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        limit = distance / timeout
        cv2.circle(img, px(limit, timeout), 5, color, -1)  # 이 속도보다 느리면 이 구간이 제한 시간을 넘는다
    cv2.putText(img, f"solid: distance / speed   dashed: with ramps (A={a:g} mm/s^2, assumed)", (250, top + 20 + 18 * len(spec)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    Path("captures").mkdir(exist_ok=True)
    cv2.imwrite("captures/speed_sweep.png", img)


def main() -> None:
    raw = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place_all = move_path.read_json(move_path.PLACE_PATH, "연습이면 0_make_sample.py, 실습실이면 1_save_place.py를 먼저 실행하세요.")
    limits = robot_io.load_limits(move_path.ROBOT_PATH)
    target = move_path.apply_offset(raw, move_path.load_offset(False, False))
    place = move_path.choose_place(place_all, raw["name"])
    timeout = limits.timeout_s

    base = build_path(20.0, target, place, limits)
    dist = distances(base)
    print(f"제한 시간 {timeout:.0f} s, 구간 거리와 이 구간을 통과하는 가장 느린 속도(거리 ÷ {timeout:.0f} s)")
    print("구간  이름           거리(mm)  한계 속도(mm/s)")
    for n, ((name, _, _), d) in enumerate(zip(base[1:], dist), 2):
        print(f"{n}    {name:10s} {d:9.1f}  {d / timeout:10.2f}")
    print(f"→ 가장 긴 구간 {max(dist):.1f} mm가 전체 속도의 하한을 정한다: {max(dist) / timeout:.2f} mm/s")

    print(f"\n속도를 TRAVEL_MM_S, NEAR_MM_S 둘 다 같은 값으로 바꿔 본다 (가속도 A = {ACCEL_MM_S2:g} mm/s², 가정값)")
    print("속도   2~6번 합계(거리÷속도)  가장 긴 구간  이동 전 검사        가속·감속 포함 합계  가속·감속 포함 가장 긴 구간")
    for v in SPEEDS_MM_S:
        path = build_path(v, target, place, limits)
        seconds = [s for s in move_path.segment_seconds(path) if s is not None]
        try:
            move_path.check_path(path, limits)
            result = "통과"
        except robot_io.SafetyError as e:
            stopped = re.search(r"경유점 (\d)", str(e))[1]
            result = f"거부(경유점 {stopped})"
        ramped = [ramp_seconds(d, v, ACCEL_MM_S2) for d in dist]
        over = " > 제한 시간" if max(ramped) > timeout else ""
        print(f"{v:4g}   {sum(seconds):8.1f} s            {max(seconds):6.1f} s     {result:12s}   {sum(ramped):8.1f} s           {max(ramped):6.1f} s{over}")

    colors = [(200, 80, 0), (0, 140, 255), (60, 160, 60)]
    spec = {f"seg{n}": (dist[n - 2], c) for n, c in zip((2, 4, 5), colors)}
    plot(spec, timeout, ACCEL_MM_S2)
    print("저장: captures/speed_sweep.png")


if __name__ == "__main__":
    main()
