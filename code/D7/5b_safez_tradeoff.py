"""D7 실습 5 더 해 보기 — SAFE_Z_MM을 바꿀 때 물건 위 여유와 2~6번 예상 합계가 어떻게 같이 움직이는지 본다.

실행: python 5b_safez_tradeoff.py
- 2_move_path.py의 make_path(), check_path()를 SAFE_Z_MM만 바꿔 그대로 부른다. 로봇에 연결하지 않는다.
- 여유 = SAFE_Z_MM − 가장 높은 물건 윗면 Z. 아래 HIGHEST_TOP_Z_MM은 연습 가정값이다. 우리 조는 실습 5 「실물 측정」에서 구한 값으로 고친다.
결과: captures/safez_tradeoff.csv
"""

import csv
import importlib
from pathlib import Path

mp = importlib.import_module("2_move_path")
HIGHEST_TOP_Z_MM = 150.0  # 작업대 위 가장 높은 물건 윗면 Z (mm). 연습 가정값(t09와 같다)
CANDIDATES = (160.0, 170.0, 180.0, 200.0, 250.0, 300.0, 350.0, 400.0, 450.0)
OUT_PATH = Path("captures") / "safez_tradeoff.csv"


def verdict(safe_z: float, path: list[tuple], limits) -> str:
    """check_path()가 막으면 그 이유, 통과해도 물건 윗면 + DOWN_MM 이하면 코드가 모르는 위험을 적는다."""
    try:
        mp.check_path(path, limits)
    except mp.robot_io.SafetyError as e:
        return f"거부: {e}"
    if safe_z <= HIGHEST_TOP_Z_MM + mp.DOWN_MM:
        return f"통과했지만 물건에 걸린다 ({HIGHEST_TOP_Z_MM:.0f} + DOWN_MM {mp.DOWN_MM:.0f} = {HIGHEST_TOP_Z_MM + mp.DOWN_MM:.0f} mm 이하)"
    return "통과"


def main() -> None:
    raw = mp.read_json(mp.BASE_PATH, "D6 2_to_base.py를 먼저 실행하세요.")
    place_all = mp.read_json(mp.PLACE_PATH, "연습이면 0_make_sample.py, 실습실이면 1_save_place.py를 먼저 실행하세요.")
    limits = mp.robot_io.load_limits(mp.ROBOT_PATH)
    target = mp.apply_offset(raw, mp.load_offset(False, False))
    place = mp.choose_place(place_all, raw["name"])
    original = mp.SAFE_Z_MM

    print(f"가장 높은 물건 윗면 Z {HIGHEST_TOP_Z_MM:.0f} mm (연습 가정), DOWN_MM {mp.DOWN_MM:.0f}, 속도 {mp.TRAVEL_MM_S:g}/{mp.NEAR_MM_S:g} mm/s, Z 위쪽 끝 {limits.workspace_mm[2][1]:.0f} mm")
    print("SAFE_Z_MM   물건 위 여유   2~6번 합계   판정")
    rows = []
    try:
        for safe_z in CANDIDATES:
            mp.SAFE_Z_MM = safe_z  # make_path()가 이 값을 읽는다
            path = mp.make_path(target, place, limits.tool_rotation_deg)
            total = sum(s for s in mp.segment_seconds(path) if s is not None)
            result = verdict(safe_z, path, limits)
            rows.append([safe_z, safe_z - HIGHEST_TOP_Z_MM, round(total, 2), result])
            print(f"{safe_z:7.0f} mm {safe_z - HIGHEST_TOP_Z_MM:8.0f} mm {total:9.1f} s   {result}")
    finally:
        mp.SAFE_Z_MM = original

    ok = [r for r in rows if r[3] == "통과"]
    if len(ok) >= 2:
        slope = (ok[-1][2] - ok[0][2]) / (ok[-1][1] - ok[0][1])
        print(f"통과한 값 {ok[0][0]:.0f}~{ok[-1][0]:.0f} mm: 여유 1 mm를 더 두면 합계가 {slope:.2f} s 늘어난다 (위아래 4구간 × 1 mm ÷ {mp.NEAR_MM_S:g} mm/s)")
    OUT_PATH.parent.mkdir(exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["safe_z_mm", "clearance_mm", "total_s", "verdict"], *rows])
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
