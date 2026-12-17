"""D8 실습 1 더 해 보기 — GRIP_WAIT_S를 0.1~1.0 s로 바꿔 가며 연습 그리퍼의 경고와 시간이 어떻게 달라지는지 표로 본다.

실행: python 1b_wait_sweep.py
- gripper_io.py와 1_pick_place.py는 고치지 않는다. 같은 경로(base_target.json, offset.json, place.json)로 예상 시간을 계산하고, 연습 그리퍼의 settled()로 경고 여부를 묻는다
- 로봇도 DO도 움직이지 않는다. 연습 그리퍼의 가정(FAKE_CLOSE_S)에 대한 표이고 실제 그리퍼의 값이 아니다
- 한 회에는 DO를 바꾸는 곳이 2번, 5번 두 곳이라 기다림이 두 번 들어간다
- 저장: captures/wait_sweep.csv
"""

import csv
import importlib
import sys
from pathlib import Path

import gripper_io

pick = importlib.import_module("1_pick_place")
move_path, robot_io = pick.move_path, pick.robot_io

WAITS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)  # 훑어볼 GRIP_WAIT_S (s)
MARGIN_S = 0.1  # 경고가 없는 가장 짧은 값에 더해 볼 여유 (s)
OUT = Path("captures/wait_sweep.csv")


def main() -> None:
    target = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place = move_path.read_json(pick.PLACE_PATH, "D7 폴더에서 0_make_sample.py를 먼저 실행하세요.")
    limits = robot_io.load_limits(move_path.ROBOT_PATH)
    target = move_path.apply_offset(target, pick.read_offset(False))
    place, _ = pick.choose_spot(place, target["name"])
    seconds = [s for s in move_path.segment_seconds(move_path.make_path(target, place, limits.tool_rotation_deg)) if s is not None]
    gripper = gripper_io.FakeGripper()
    print(f"연습 그리퍼는 {gripper_io.FAKE_CLOSE_S:g} s 안에 다 닫히거나 열린다고 가정했다 (현재 GRIP_WAIT_S {gripper_io.GRIP_WAIT_S:g} s)")
    print("GRIP_WAIT_S  경고  DO 켜진 예상  기다림 합계(2회)  한 회 모션 예상")
    rows = []
    for wait in WAITS:
        warn = not gripper.settled(wait)
        do_on = sum(seconds[1:4]) + wait  # 1_pick_place.py의 do_on_s와 같은 식 (반올림 전)
        total = sum(seconds) + 2 * wait  # 이동 2~6번 + 기다림 2번. 1번 구간과 홈 복귀는 뺐다
        rows.append({"grip_wait_s": wait, "warning": str(warn).lower(), "do_on_s": round(do_on, 1), "wait_sum_s": round(2 * wait, 1), "cycle_s": round(total, 1)})
        print(f"{wait:>8.1f} s  {'경고' if warn else '없음'}  {do_on:>9.1f} s  {2 * wait:>12.1f} s  {total:>10.1f} s")
    ok = [r for r in rows if r["warning"] == "false"]
    first = ok[0]
    print(f"경고가 없는 가장 짧은 값: {first['grip_wait_s']:g} s. 이보다 줄이면 경고가 나오고, 여유로 {MARGIN_S:g} s를 더 두면 한 회에 {2 * MARGIN_S:.1f} s가 는다")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {OUT.as_posix()}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("인자 없이 실행하세요: python 1b_wait_sweep.py")
    main()
