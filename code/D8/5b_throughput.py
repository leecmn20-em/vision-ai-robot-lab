"""D8 실습 5 더 해 보기 — 단계별 시간으로 10분에 몇 개를 옮기는지 어림하고, 어느 단계를 먼저 줄일지 정한다.

실행: python 5b_throughput.py          연습 줄 (run_log.csv의 연습 완주, 장면마다 마지막 줄)
      python 5b_throughput.py real     실습실 완주 줄 (실습 4 시간대 줄은 뺀다. 2_run_all.py summary와 같은 규칙)
- 한 회 시간 = 단계 시간의 합. 한 단계를 2배 빠르게 하면 그 단계만 절반이 되고 나머지는 그대로다(t08)
- 연습 로봇은 바로 도착해 모션+DO가 1 s대다. 연습은 그 단계를 경로 예상(1번 구간 + 경로 합계 + DO 대기 1.0 s)으로 바꾼다. 홈 복귀는 연습에서 잴 수 없어 뺀다
- 실습실 줄의 모션+DO에는 Enter와 브리지 접속을 기다린 시간이 들어 있다. 그 시간은 사람이 줄일 수 있다
- captures/throughput.csv에 표를 저장한다
"""

import csv
import importlib
import sys
from pathlib import Path

run_all = importlib.import_module("2_run_all")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다
STAGES = run_all.STAGES
SPEEDUP = 2.0  # 한 단계만 이만큼 빠르게 했다고 가정한다
WINDOW_S = 600  # 10분


def pick_rows(real: bool) -> list[dict[str, str]]:
    """한 회 시간을 구할 run_log.csv 완주 줄."""
    log = run_all.read_csv(run_all.LOG_PATH)
    if real:
        return [r for r in log if r["모드"] == "실습실" and r["결과"] == "완주" and not run_all.PRACTICE4_START <= r["시각"][11:16] < run_all.PRACTICE5_START]
    return list({r["장면"]: r for r in log if r["모드"] == "연습" and r["결과"] == "완주"}.values())  # 장면마다 마지막 완주 줄


def stage_times(real: bool, rows: list[dict[str, str]]) -> list[float]:
    times = run_all.averages(rows)
    if real:
        return times
    pick = [r for r in run_all.read_csv(run_all.PICK_LOG) if r["mode"] == "practice" and r["completed"] == "true" and r.get("expected_first_leg_s")]
    if not pick:
        raise SystemExit("captures/pick_place_log.csv에 연습 완주 줄이 없습니다. python 2_run_all.py를 먼저 실행하세요.")
    first, route = run_all.mean_of(pick, "expected_first_leg_s"), run_all.mean_of(pick, "expected_total_s")
    times[3] = first + route + 1.0
    print(f"연습: 모션+DO는 연습 로봇이 바로 도착해서 경로 예상 {times[3]:.1f} s로 바꿨다 (연습 완주 줄 {len(pick)}개 평균: 1번 구간 {first:.1f} + 경로 합계 {route:.1f} + DO 대기 1.0)")
    return times


def main() -> None:
    if sys.argv[1:] not in ([], ["real"]):
        raise SystemExit("모드는 real만 쓴다. 연습은 인자 없이 실행하세요: python 5b_throughput.py")
    real = sys.argv[1:] == ["real"]
    rows = pick_rows(real)
    if not rows:
        raise SystemExit(f"run_log.csv에 {'실습실' if real else '연습'} 완주 줄이 없습니다. python 2_run_all.py{' real' if real else ''}를 먼저 실행하세요.")
    times = stage_times(real, rows)
    total = sum(times)
    print(f"기준: {'실습실' if real else '연습'} 완주 {len(rows)}줄의 단계별 평균")
    print(f"지금 한 회 {total:.1f} s → 10분에 {WINDOW_S / total:.1f}개 (사람이 Enter를 누르는 시간 제외)\n")
    print(f"단계  시간 s  몫  | {SPEEDUP:g}배 빠르게: 한 회 s  10분 개수 | 0 s로 줄이면: 10분 개수")
    table = []
    for name, t in zip(STAGES, times):
        fast = total - t + t / SPEEDUP
        floor = total - t  # 이 단계를 0 s로 줄여도 남는 시간
        table.append({"stage": name, "time_s": round(t, 2), "share_pct": round(100 * t / total, 1), "fast_total_s": round(fast, 2), "fast_per_10min": round(WINDOW_S / fast, 2), "zero_per_10min": round(WINDOW_S / floor, 2)})
        print(f"{name}  {t:.1f}  {t / total:.0%}  | {fast:.1f}  {WINDOW_S / fast:.1f}  | {WINDOW_S / floor:.1f}")
    best = max(table, key=lambda r: r["share_pct"])
    print(f"\n먼저 줄일 단계: {best['stage']} (몫 {best['share_pct']:.0f}%). {SPEEDUP:g}배 빠르게 하면 10분에 {best['fast_per_10min']:.1f}개가 된다")
    others = [r for r in table if r is not best]
    print(f"나머지 세 단계를 모두 {SPEEDUP:g}배 빠르게 해도 한 회는 {best['time_s'] + sum(r['time_s'] for r in others) / SPEEDUP:.1f} s다")
    Path("captures").mkdir(exist_ok=True)
    with Path("captures/throughput.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("저장: captures/throughput.csv")


if __name__ == "__main__":
    main()
