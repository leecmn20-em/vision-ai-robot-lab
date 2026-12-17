"""D7 실습 4 더 해 보기 — D6 보정이 5회 어긋남의 평균과 흩어짐을 각각 얼마나 바꾸는지 본다.

실행: python 4b_offset_effect.py          submit.py의 ARRIVE_DX_MM, ARRIVE_DY_MM(보정 켠 5회)와 ../D6/offset.json으로 계산한다
      python 4b_offset_effect.py sample   연습 값(3_arrival_error.py sample과 같은 가상 어긋남)으로 계산한다
보정을 끈 5회는 따로 재지 않았다. 보정은 목표를 (dx_mm, dy_mm)만큼 옮기므로 끝단도 그만큼 옮겨 간다고 보고,
  보정 끈 어긋남(추정) = 켠 어긋남 − 보정,  부호를 반대로 적은 보정(F3) = 켠 어긋남 − 2 × 보정
로 구한다. 같은 자리 1회를 실제로 nooffset으로 잰 값(submit.py)이 있으면 이 추정과 견준다.
결과: captures/offset_effect.csv
"""

import csv
import importlib
import json
import math
import statistics
import sys
from pathlib import Path

arrival = importlib.import_module("3_arrival_error")  # submit.py 값과 연습 값을 이미 읽는다
OFFSET_PATH = Path("../D6/offset.json")
OUT_PATH = Path("captures") / "offset_effect.csv"


def stats(dx: list[float], dy: list[float]) -> list[float]:
    """평균 dx, 평균 dy, 거리 평균, 거리 최대, dx 표준편차, dy 표준편차."""
    dist = [math.hypot(a, b) for a, b in zip(dx, dy)]
    return [statistics.fmean(dx), statistics.fmean(dy), statistics.fmean(dist), max(dist), statistics.pstdev(dx), statistics.pstdev(dy)]


def main() -> None:
    if sys.argv[1:] not in ([], ["sample"]):
        raise SystemExit("인자는 없거나 sample 하나다. python 4b_offset_effect.py 또는 python 4b_offset_effect.py sample")
    if not OFFSET_PATH.exists():
        raise SystemExit("../D6/offset.json이 없습니다. D6 5_make_offset.py를 실행하거나 D7 0_make_sample.py로 연습 값을 만드세요.")
    offset = json.loads(OFFSET_PATH.read_text(encoding="utf-8"))
    ox, oy = offset["dx_mm"], offset["dy_mm"]
    values = arrival.ARRIVE_DX_MM + arrival.ARRIVE_DY_MM
    sample = sys.argv[1:] == ["sample"] or any(v is None for v in values)
    dx, dy = (arrival.SAMPLE_DX, arrival.SAMPLE_DY) if sample else (arrival.ARRIVE_DX_MM, arrival.ARRIVE_DY_MM)
    print("어긋남 5회: " + ("연습 값(가상). 보정 " if sample else "실습실 값(submit.py). 보정 ") + f"dx {ox:+.2f}, dy {oy:+.2f} mm" + (" (연습 파일)" if offset.get("practice") else ""))

    cases = [
        ("보정 끈(추정)", [a - ox for a in dx], [b - oy for b in dy]),
        ("보정 켠(잰 값)", dx, dy),
        ("부호 반대(추정)", [a - 2 * ox for a in dx], [b - 2 * oy for b in dy]),
    ]
    print("회   보정 끈 거리   보정 켠 거리   부호 반대 거리 (mm)")
    for i in range(len(dx)):
        print(f"{i + 1}   " + "".join(f"{math.hypot(c[1][i], c[2][i]):12.2f}   " for c in cases))
    print("                평균 dx  평균 dy  거리 평균  거리 최대  dx 표준편차  dy 표준편차")
    rows, found = [], []
    for label, cx, cy in cases:
        s = stats(cx, cy)
        found.append(s)
        print(f"{label:<10}" + "".join(f"{v:9.2f}" for v in s[:2]) + f"{s[2]:10.2f}{s[3]:10.2f}{s[4]:12.2f}{s[5]:12.2f}")
        rows.append([label, *[f"{v:.3f}" for v in s]])
    off, on = found[0], found[1]
    print(f"보정이 옮긴 것: 평균 거리 {off[2]:.2f} → {on[2]:.2f} mm. 표준편차는 dx {off[4]:.2f} → {on[4]:.2f}, dy {off[5]:.2f} → {on[5]:.2f}로 그대로다 (모든 회를 같은 만큼 옮긴다)")
    print(f"보정 뒤 남은 것: 흩어짐 √(σx²+σy²) = {math.hypot(on[4], on[5]):.2f} mm, 평균 거리 {on[2]:.2f} mm")
    if not sample and all(isinstance(v, (int, float)) for v in (arrival.L3_DX_MM, arrival.L3_DY_MM, arrival.NOOFFSET_DX_MM, arrival.NOOFFSET_DY_MM)):
        gap = math.hypot(arrival.L3_DX_MM - ox - arrival.NOOFFSET_DX_MM, arrival.L3_DY_MM - oy - arrival.NOOFFSET_DY_MM)
        print(f"같은 자리 1회: 보정 켠 값에서 보정을 뺀 추정이 nooffset 실측과 {gap:.2f} mm 다르다 (자 눈금 {arrival.RULER_TICK_MM} mm)")

    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["case", "mean_dx", "mean_dy", "mean_dist", "max_dist", "std_dx", "std_dy"], *rows])
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
