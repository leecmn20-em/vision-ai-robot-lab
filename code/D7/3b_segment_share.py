"""D7 실습 3 더 해 보기 — 경로 구간 2~6번 중 어느 구간이 시간을 가장 많이 쓰는지 본다.

실행: python 3b_segment_share.py
- 2_move_path.py의 make_path()와 segment_seconds()를 그대로 불러 쓴다. 로봇에 연결하지 않는다.
- 놓을 곳이 멀 때(place.json의 공통, by_class)와 물체 바로 옆일 때(+X 60 mm)를 같은 설정으로 비교한다.
- captures/path_log.csv에 실습실 완주(real, 6개 경유점, home_ok 1)가 있으면 실제 시간 몫도 붙인다. 없으면 연습이라 예상 시간만 낸다.
결과: captures/segment_share.csv
"""

import csv
import importlib
from pathlib import Path

mp = importlib.import_module("2_move_path")
NEAR_DX_MM = 60.0  # 가까운 놓을 곳: 물체에서 +X로 이만큼. SAME_SPOT_MM 50 mm보다 멀어야 같은 자리로 거부되지 않는다
OUT_PATH = Path("captures") / "segment_share.csv"
VERTICAL = (2, 3, 5, 6)  # 위아래로 오가는 구간 번호


def seconds_of(target: dict, spot: dict, rotation: tuple) -> list[float]:
    """경유점 2~6번 구간의 예상 시간(s) 5개."""
    return [s for s in mp.segment_seconds(mp.make_path(target, spot, rotation)) if s is not None]


def real_runs() -> list[dict]:
    path = mp.LOG_PATH
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["mode"] == "real" and r["reached"] == "6" and r.get("home_ok") == "1"]


def main() -> None:
    raw = mp.read_json(mp.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place_all = mp.read_json(mp.PLACE_PATH, "연습이면 0_make_sample.py, 실습실이면 1_save_place.py를 먼저 실행하세요.")
    limits = mp.robot_io.load_limits(mp.ROBOT_PATH)
    target = mp.apply_offset(raw, mp.load_offset(False, False))
    spots = [("공통", mp.choose_place(place_all, ""))] + [(name, mp.choose_place(place_all, name)) for name in place_all.get("by_class") or {}]
    spots.append((f"물체 옆 +{NEAR_DX_MM:.0f}", {"x_mm": target["x_mm"] + NEAR_DX_MM, "y_mm": target["y_mm"], "z_mm": place_all["z_mm"]}))

    print(f"SAFE_Z_MM {mp.SAFE_Z_MM:.0f}  DOWN_MM {mp.DOWN_MM:.0f}  속도 {mp.TRAVEL_MM_S:g}/{mp.NEAR_MM_S:g} mm/s  (예상 시간 = 거리 ÷ 속도, s)")
    print("놓을 곳          2번    3번    4번    5번    6번   합계   가장 긴 구간      위아래 몫")
    rows = []
    for label, spot in spots:
        sec = seconds_of(target, spot, limits.tool_rotation_deg)
        total = sum(sec)
        top = max(range(5), key=lambda i: sec[i])
        vert = sum(sec[n - 2] for n in VERTICAL) / total * 100
        print(f"{label:<12}" + "".join(f"{s:7.1f}" for s in sec) + f"{total:7.1f}   {top + 2}번 {sec[top]:4.1f} s {sec[top] / total * 100:3.0f}%   {vert:5.1f}%")
        rows.append([label, *[f"{s:.2f}" for s in sec], f"{total:.2f}", top + 2, f"{vert:.1f}"])

    runs = real_runs()
    if runs:
        act = [sum(float(r[f"t{n}_s"]) for r in runs) / len(runs) for n in range(2, 7)]
        total = sum(act)
        print(f"실습실 완주 {len(runs)}회 평균 실제 시간(s): " + "  ".join(f"{n}번 {s:.1f}({s / total * 100:.0f}%)" for n, s in zip(range(2, 7), act)) + f"  합계 {total:.1f}")
        rows.append([f"실제 평균 {len(runs)}회", *[f"{s:.2f}" for s in act], f"{total:.2f}", 2 + max(range(5), key=lambda i: act[i]), f"{sum(act[n - 2] for n in VERTICAL) / total * 100:.1f}"])
    else:
        print("path_log.csv에 실습실 완주가 없어 예상 시간만 냈다(연습 값).")

    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["place", "s2", "s3", "s4", "s5", "s6", "total_s", "longest", "vertical_pct"], *rows])
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
