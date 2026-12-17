"""D8 실습 2 더 해 보기 — run_log.csv의 장면별 단계 시간에서 평균, 최소, 최대, 폭(최대 − 최소)을 구해 어느 단계가 가장 흔들리는지 본다.

실행: python 2a_stage_spread.py          연습 완주 줄 (장면마다 마지막 줄 하나, summary와 같다)
      python 2a_stage_spread.py real     실습실 완주 줄 (실습 4·5 시간대 줄을 빼지 않고 모두 쓴다)
- run_log.csv만 읽는다. 아무것도 실행하지 않는다
- 시간은 0.1 s 단위로 적혀 있어 폭이 0.1~0.2 s인 값은 잰 단위와 같다. 폭을 평균으로 나눈 비율도 함께 본다
- 5회(D9 시연)를 어림할 때 평균 × 5와 최대 × 5를 나란히 놓는다
- 저장: captures/stage_spread.csv
"""

import csv
import statistics
import sys
from pathlib import Path

LOG_PATH = Path("run_log.csv")
OUT = Path("captures/stage_spread.csv")
STAGES = ("촬영", "검출", "좌표변환", "모션+DO")
RESOLUTION_S = 0.1  # run_log.csv가 시간을 적는 단위 (s)


def main() -> None:
    if sys.argv[1:] not in ([], ["real"]):
        raise SystemExit("인자는 real만 쓴다. 연습은 인자 없이: python 2a_stage_spread.py")
    mode = "실습실" if sys.argv[1:] == ["real"] else "연습"
    if not LOG_PATH.exists():
        raise SystemExit("run_log.csv가 없습니다. python 2_run_all.py 0 ~ 4를 먼저 실행하세요.")
    with LOG_PATH.open(encoding="utf-8-sig", newline="") as f:
        done = [r for r in csv.DictReader(f) if r["모드"] == mode and r["결과"] == "완주"]
    rows = list({r["장면"]: r for r in done}.values()) if mode == "연습" else done  # 연습은 장면마다 마지막 줄
    if len(rows) < 2:
        raise SystemExit(f"{mode} 완주 줄이 {len(rows)}개입니다. 2개 이상 있어야 흔들림을 잴 수 있습니다.")
    print(f"{mode} 완주 {len(rows)}회 (run_log.csv)")
    print("단계        평균    최소    최대     폭   폭÷평균")
    stats = []
    for s in STAGES:
        v = [float(r[f"{s}_s"]) for r in rows]
        mean = statistics.fmean(v)
        stats.append({"stage": s, "mean_s": round(mean, 2), "min_s": min(v), "max_s": max(v), "spread_s": round(max(v) - min(v), 1), "spread_over_mean": round((max(v) - min(v)) / mean, 2)})
        print(f"{s:<8} {mean:>6.1f} s {min(v):>5.1f} s {max(v):>5.1f} s {max(v) - min(v):>4.1f} s {(max(v) - min(v)) / mean:>7.0%}")
    widest = max(stats, key=lambda r: r["spread_s"])
    relative = max(stats, key=lambda r: r["spread_over_mean"])
    print(f"폭이 가장 큰 단계: {widest['stage']} ({widest['spread_s']:.1f} s)   평균에 비해 가장 흔들린 단계: {relative['stage']} ({relative['spread_over_mean']:.0%})")
    print(f"잰 단위 {RESOLUTION_S:g} s: 폭이 이 단위 이하인 단계는 {', '.join(r['stage'] for r in stats if r['spread_s'] <= RESOLUTION_S) or '없음'}")
    mean_total = sum(r["mean_s"] for r in stats)
    max_total = sum(r["max_s"] for r in stats)
    print(f"한 회 평균 {mean_total:.1f} s, 단계마다 최대 {max_total:.1f} s → 5회 어림 평균 × 5 = {5 * mean_total:.0f} s, 최대 × 5 = {5 * max_total:.0f} s")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    print(f"저장: {OUT.as_posix()}")


if __name__ == "__main__":
    main()
