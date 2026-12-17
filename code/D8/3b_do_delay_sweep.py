"""D8 실습 3 더 해 보기 — DO가 켜진 시간이 예상보다 길어지면 한 회가 얼마나 늘고, 어디서 제한 시간 검사에 걸리는지 표로 본다.

실행: python 3b_do_delay_sweep.py
- 기준 값: captures/pick_place_log.csv의 마지막 완주 줄. captures/do_timing.csv가 있으면 실습실 줄과 거기의 평균 비율(손으로 잰 값 ÷ 예상)을, 없으면 연습 줄과 비율 1.000을 쓴다(연습은 비율을 잴 수 없다)
- 표 1: 3~5번 구간(DO가 켜진 동안의 이동)이 예상의 r배 걸린다고 두고 한 회와 가장 긴 구간을 본다. 움직이는 중에는 D6 robot_io가 구간마다 timeout_s 안에 도착했는지 본다
- 표 2: DO가 바뀐 뒤 다 닫히는 데 d s가 걸린다고 두고 GRIP_WAIT_S를 얼마로 해야 하는지, 한 회가 얼마나 느는지 본다
- 로봇도 DO도 움직이지 않는다. 파일만 읽는다. captures/do_delay_sweep.csv에 두 표를 저장한다
"""

import csv
import importlib
import math
import sys
from pathlib import Path

import gripper_io

D7_DIR = Path("../D7")
sys.path.insert(0, str(D7_DIR))
move_path = importlib.import_module("2_move_path")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다
PICK_LOG = Path("captures/pick_place_log.csv")
TIMING = Path("captures/do_timing.csv")
OUT = Path("captures/do_delay_sweep.csv")
RATIOS = (1.0, 1.1, 1.25, 1.5, 2.0)  # 표 1에서 볼 r. 손으로 잰 비율과 멈추는 경계 양쪽 값은 따로 더한다
DELAYS_S = (0.2, 0.4, 0.5, 0.8, 1.5, 3.0)  # 표 2에서 볼 DO가 다 닫히는 시간 d (s)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def longest_leg_s(row: dict[str, str]) -> float:
    """경로 표 2~6번 구간 중 가장 긴 구간의 예상 시간. 로그에는 경유점이 없어 물체 자리, 놓을 곳, 2번 Z, 예상 합계에서 다시 구한다."""
    down = move_path.SAFE_Z_MM - float(row["grip_z_mm"])  # 1→2, 2→3 (수직)
    across = math.dist((float(row["object_x_mm"]), float(row["object_y_mm"])), (float(row["place_x_mm"]), float(row["place_y_mm"])))  # 3→4 (수평)
    up_down2 = (float(row["expected_total_s"]) - across / move_path.TRAVEL_MM_S) * move_path.NEAR_MM_S - 2 * down  # 4→5와 5→6의 거리 합
    return max(down / move_path.NEAR_MM_S, across / move_path.TRAVEL_MM_S, up_down2 / 2 / move_path.NEAR_MM_S)


def main() -> None:
    timing = read_rows(TIMING)
    mode = "real" if timing else "practice"
    done = [r for r in read_rows(PICK_LOG) if r["mode"] == mode and r["completed"] == "true"]
    if not done:
        raise SystemExit(f"captures/pick_place_log.csv에 {mode} 완주 줄이 없습니다. python 1_pick_place.py{' real' if timing else ''}를 먼저 실행하세요. 이 스크립트는 로봇을 움직이지 않는다.")
    row = done[-1]
    route, do_on = float(row["expected_total_s"]), float(row["expected_do_on_s"])
    timeout = move_path.robot_io.load_limits(move_path.ROBOT_PATH).timeout_s
    longest = longest_leg_s(row)
    base = route + 2 * gripper_io.GRIP_WAIT_S  # 2_run_all.py의 예상과 같다: 경로 합계 + DO 대기 두 번
    measured = sum(float(r["ratio"]) for r in timing) / len(timing) if timing else 1.0
    print(f"기준: {'실습실' if timing else '연습'} 줄 (시각 {row['time']}). 경로 합계 {route:.1f} s, DO 켜진 예상 {do_on:.1f} s, 가장 긴 구간 {longest:.1f} s, 제한 시간 {timeout:.0f} s, 한 회(이동+DO 대기) {base:.1f} s")
    print(f"손으로 잰 비율: {f'{measured:.3f} (do_timing.csv {len(timing)}줄 평균)' if timing else '없음 (do_timing.csv가 없다. 연습은 비율을 잴 수 없어 1.000으로 둔다)'}")
    out = []
    print("\n표 1. 3~5번 구간이 예상의 r배 걸릴 때")
    print("r      DO 켜진 s  한 회 s   늘어남    가장 긴 구간 s  제한 시간 검사")
    edge = math.floor(timeout / longest * 100) / 100  # 이 r까지 통과하고 0.01 더 크면 멈춘다
    for r in sorted({*RATIOS, round(measured, 3), edge, round(edge + 0.01, 2)}):
        cycle = base + (r - 1) * do_on
        stop = longest * r > timeout
        out.append({"table": 1, "x": r, "do_on_s": round(do_on * r, 1), "cycle_s": "" if stop else round(cycle, 1), "longest_leg_s": round(longest * r, 1), "verdict": "멈춤" if stop else "통과"})
        mark = "  <- 손으로 잰 값" if timing and r == round(measured, 3) else ""
        print(f"{r:<6.3f} {do_on * r:8.1f}  {'—' if stop else format(cycle, '.1f'):>7}  {'—' if stop else format(cycle / base - 1, '+.1%'):>7}  {longest * r:12.1f}    {'멈춤: ' + format(timeout, '.0f') + ' s 안에 도착하지 않음' if stop else '통과'}{mark}")
    print(f"→ 구간이 예상의 {timeout / longest:.2f}배보다 느려지면 멈춘다. 움직이기 전 검사는 r = 1(예상)로 하므로 항상 통과한다")
    print(f"\n표 2. DO가 바뀐 뒤 다 닫히는 데 d s가 걸릴 때 (지금 GRIP_WAIT_S = {gripper_io.GRIP_WAIT_S:g} s)")
    print("d s    지금 값으로 충분한가  필요한 GRIP_WAIT_S  한 회 s   늘어남   제한 시간 검사")
    for d in DELAYS_S:
        need = max(d, gripper_io.GRIP_WAIT_S)
        cycle = base + 2 * (need - gripper_io.GRIP_WAIT_S)
        ok = gripper_io.GRIP_WAIT_S >= d
        out.append({"table": 2, "x": d, "do_on_s": "", "cycle_s": round(cycle, 1), "longest_leg_s": round(longest, 1), "verdict": "충분" if ok else "모자람"})
        print(f"{d:<6.1f} {'충분' if ok else '모자람':<19} {need:>14.1f}   {cycle:7.1f}  {cycle / base - 1:+7.1%}   검사에 안 걸림")
    print("→ DO 기다림은 어느 이동 구간에도 들어 있지 않아 제한 시간 검사는 DO가 느려도 막지 않는다. 모자람은 GRIP_WAIT_S와 wait_ok로 본다")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"저장: {OUT.as_posix()}")


if __name__ == "__main__":
    main()
