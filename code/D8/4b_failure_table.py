"""D8 실습 4 더 해 보기 — run_log.csv의 멈춘 줄을 단계·이유별로 세고, 「완주」인데 틀린 줄을 파일에서 찾아 표로 만든다.

실행: python 4b_failure_table.py          연습 줄 (run_log.csv 모드 「연습」, pick_place_log.csv mode practice)
      python 4b_failure_table.py real     실습실 줄
- 표 1: 멈춘 줄을 결과(멈춘 단계)와 이유 앞부분으로 묶어 센다. 숫자는 N으로 바꿔 같은 이유를 한 줄로 합친다
- 표 2: 멈추지 않는 실패 4가지(README 「멈추지 않는 실패 4가지」)를 완주 줄에서 찾는다. 로그만 읽는 규칙이라 의심 줄을 보인다. 맞는지는 시각을 실습 순서와 맞춰 본다
  1 오프셋 부호가 다른 완주 줄과 반대   2 물체 이름이 지금 by_class에 있는데 단일 자리로 갔다   3 DO를 끈 경유점이 켠 경유점보다 앞이다   4 직전 run_log 줄이 멈춘 실행인데 그 뒤에 완주 줄이 있다
- 아무것도 실행하지 않는다. captures/failure_table.csv에 두 표를 저장한다
"""

import csv
import importlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

run_all = importlib.import_module("2_run_all")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다
PLACE_PATH = Path("../D7/place.json")
OUT = Path("captures/failure_table.csv")
SIGN_TEXT = {-1: "−", 0: "0", 1: "+"}


def sign(v: float) -> int:
    return (v > 0) - (v < 0)


def stop_table(log: list[dict[str, str]]) -> list[dict]:
    """멈춘 줄을 (결과, 이유 앞부분)으로 묶는다."""
    groups: dict[tuple[str, str], list[str]] = {}
    for r in log:
        if r["결과"] != "완주":
            key = (r["결과"], re.sub(r"-?\d+(\.\d+)?", "N", re.split(r"(?<=다)[.] ", r["멈춘 이유"])[0])[:60])
            groups.setdefault(key, []).append(r["시각"][11:19])
    return [{"kind": "stop", "name": f"{stage} / {reason}", "count": len(times), "last": times[-1]} for (stage, reason), times in sorted(groups.items())]


def silent_checks(done: list[dict[str, str]], log: list[dict[str, str]]) -> list[tuple[str, list[str]]]:
    """멈추지 않는 실패 4가지의 의심 줄. (검사 이름, 줄마다 한 문장)."""
    by_class = json.loads(PLACE_PATH.read_text(encoding="utf-8")).get("by_class", {}) if PLACE_PATH.exists() else {}
    signs = [(sign(float(r["offset_dx_mm"])), sign(float(r["offset_dy_mm"]))) for r in done]
    usual = Counter(signs).most_common(1)[0][0] if signs else None  # 가장 많은 오프셋 부호
    flip, spot, order, orphan = [], [], [], []
    for r, mark in zip(done, signs):
        t = r["time"][11:19]
        if mark not in (usual, (0, 0)):
            flip.append(f"{t}  오프셋 dx {r['offset_dx_mm']} dy {r['offset_dy_mm']} (다른 줄은 dx {SIGN_TEXT[usual[0]]} dy {SIGN_TEXT[usual[1]]})")
        if r["place_spot"] == "single" and r["object_name"] in by_class:
            spot.append(f"{t}  {r['object_name']}인데 단일 자리로 갔다 (지금 by_class에 {r['object_name']} 자리가 있다)")
        if int(r["do_off_waypoint"]) < int(r["do_on_waypoint"]):
            order.append(f"{t}  DO를 {r['do_on_waypoint']}번에서 켜고 {r['do_off_waypoint']}번에서 껐다")
        before = [x for x in log if x["시각"] < r["time"]]  # 한 회는 5 s 이상 걸려 자기 줄은 항상 앞선다
        if before and before[-1]["결과"] != "완주":
            orphan.append(f"{t}  직전 run_log 줄 {before[-1]['시각'][11:19]}은 「{before[-1]['결과']}」에서 멈췄다")
    return [("1 오프셋 부호가 다른 줄과 반대", flip), ("2 물체 이름의 자리가 있는데 단일 자리로 갔다", spot), ("3 DO를 끈 경유점이 켠 경유점보다 앞", order), ("4 멈춘 실행 뒤에 4단계만 따로 완주", orphan)]


def main() -> None:
    if sys.argv[1:] not in ([], ["real"]):
        raise SystemExit("모드는 real만 쓴다. 연습은 인자 없이 실행하세요: python 4b_failure_table.py")
    real = sys.argv[1:] == ["real"]
    log_mode, pick_mode = ("실습실", "real") if real else ("연습", "practice")
    log = [r for r in run_all.read_csv(run_all.LOG_PATH) if r["모드"] == log_mode]
    pick = [r for r in run_all.read_csv(run_all.PICK_LOG) if r["mode"] == pick_mode]
    if not log:
        raise SystemExit(f"run_log.csv에 {log_mode} 줄이 없습니다. python 2_run_all.py{' real' if real else ''}를 먼저 실행하세요.")
    done = [r for r in pick if r["completed"] == "true"]
    print(f"기준: {log_mode} 줄. run_log {len(log)}줄 (완주 {sum(r['결과'] == '완주' for r in log)}, 멈춤 {sum(r['결과'] != '완주' for r in log)}), pick_place_log 완주 {len(done)}줄\n")
    rows = stop_table(log)
    print("표 1. 멈춘 줄 (결과 / 이유 앞부분 · 횟수 · 마지막 시각)")
    for r in rows:
        print(f"  {r['name']}  {r['count']}건  {r['last']}")
    if not rows:
        print("  멈춘 줄이 없다")
    print("\n표 2. 완주로 끝난 줄 중 의심 줄 (멈추지 않는 실패)")
    for name, found in silent_checks(done, log):
        rows.append({"kind": "silent", "name": name, "count": len(found), "last": found[-1][:8] if found else ""})
        print(f"  {name}: {len(found)}건" + "".join(f"\n      {line}" for line in found))
    silent = sum(r["count"] for r in rows if r["kind"] == "silent")
    print(f"\n멈춘 줄 {sum(r['count'] for r in rows if r['kind'] == 'stop')}건은 run_log.csv가 이유를 적어 준다. 의심 줄 {silent}건은 결과가 「완주」라 값을 열어 읽어야 안다")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kind", "name", "count", "last"])
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {OUT.as_posix()}")


if __name__ == "__main__":
    main()
