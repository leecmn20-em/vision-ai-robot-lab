"""D2 5_mm_error — 높이 맵으로 잰 물체 높이와 자로 잰 높이의 mm 오차를 표로 만들어 mm_error.json에 저장한다.

실행: python 5_mm_error.py   (3_find_objects.py와 submit.py의 RULER_HEIGHTS_MM을 먼저 채운다)
연습: python 5_mm_error.py sample   (카메라 없이. captures/sample/objects.json과, 0_make_sample.py가 자로 잰 값을 따라 만든 높이 RULER_MM을 쓰고, 결과는 captures/sample/mm_error.json에 쓴다)
결과: captures/mm_error.json = {"day", "what", "unit", "practice", "n", "mean_abs_mm", "max_abs_mm", "rows": [{"name", "measured_mm", "reference_mm", "error_mm"}], "scene_rows": [같은 모양]}
- rows: 물체 표(objects.json)의 물체마다 한 행(#0, #1 …), 가운데·가장자리에 놓은 물체(objects_center.json, objects_edge.json)가 있으면 각각 한 행(center, edge). n, mean_abs_mm, max_abs_mm은 #0, #1 … 행만으로 낸다. center, edge 행은 평균·최대에 넣지 않는다.
- scene_rows: 7_scene_runs.py가 자로 잰 높이(--ref)와 함께 남긴 장면(scene_runs.csv)마다 한 행.
- 터미널에는 위쪽 표(#0, #1 …)와 평균·최대 줄 뒤에 「참고: 실물 측정」으로 center, edge, 실물 측정 행을 따로 적는다. 이 행들은 평균·최대에 넣지 않는다.
- 자 눈금(RULER_TICK_MM = 0.5 mm)과 견주어, 최대 오차가 눈금의 몇 배인지 출력한다. 1배 안쪽이면 자로 잰 값의 한계 안이다.
- D5 이후의 mm 오차 연결(D5 위치, D6 로봇 끝, D7 도착, D9 최종)이 이 형식으로 이어진다. 연습 파일은 practice가 true다.
- 빈칸 두 줄은 t13_error_stats.py에서 채운 줄과 같은 계산이다. 변수 이름만 다르다(m, r → measured, ref).
"""

import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np

from submit import RULER_HEIGHTS_MM

PRACTICE = "sample" in sys.argv[1:]  # 카메라 없이 연습: 실제로 찍은 captures 파일은 건드리지 않는다
CAP = Path("captures/sample") if PRACTICE else Path("captures")
RULER_TICK_MM = 0.5  # mm. 자(눈금자)의 눈금 간격. 사람이 자로 잰 값은 이만큼 틀릴 수 있다


def read_json(name: str) -> dict:
    path = CAP / name
    return json.loads(path.read_text()) if path.exists() else {}


def collect_rows() -> list[tuple[str, float, float]]:
    """물체 행 (이름, 높이 맵으로 잰 높이, 기준 높이) 목록. 기준 높이는 자로 잰 값, 연습이면 0_make_sample.py의 RULER_MM(자로 잰 값을 따라 만든 값)."""
    objects = read_json("objects.json").get("objects", [])
    if not objects:
        raise SystemExit(f"{CAP.as_posix()}/objects.json이 없거나 물체가 0개입니다. python 3_find_objects.py{' sample' if PRACTICE else ''}를 먼저 실행하세요.")
    if PRACTICE:
        refs = list(importlib.import_module("0_make_sample").RULER_MM)
    else:
        refs = list(RULER_HEIGHTS_MM) if isinstance(RULER_HEIGHTS_MM, (list, tuple)) else []
    if len(refs) != len(objects) or not all(isinstance(r, (int, float)) for r in refs):
        raise SystemExit(f"물체 표는 {len(objects)}개인데 기준 높이는 {refs}입니다. submit.py의 RULER_HEIGHTS_MM에 물체 표 순서대로 자로 잰 높이를 모두 숫자로 넣으세요.")
    rows = [(f"#{i}", o["height_mm"], ref) for i, (o, ref) in enumerate(zip(objects, refs))]
    one = max(refs)  # center, edge 장면에는 가장 높은 물체 하나만 놓는다
    for name in ("center", "edge"):
        found = read_json(f"objects_{name}.json").get("objects", [])
        if len(found) == 1:
            rows.append((name, found[0]["height_mm"], one))
    return rows


def collect_scene_rows() -> list[tuple[str, float, float]]:
    """실물 측정 행 (과제 이름, 찾은 물체 중 가장 높은 높이, 자로 잰 높이). 7_scene_runs.py가 --ref와 함께 남긴 줄만 쓴다."""
    runs = CAP / "scene_runs.csv"
    rows = []
    if not runs.exists():
        return rows
    with runs.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["ref_mm"]:
                continue
            if not r["heights_mm"]:
                print(f"{r['task']}: 찾은 물체가 0개라 오차를 잴 수 없어 표에서 뺀다. 장면을 다시 찍고 7_scene_runs.py를 다시 실행한다.")
                continue
            rows.append((r["task"], max(float(h) for h in r["heights_mm"].split(" ")), float(r["ref_mm"])))
    return rows


def print_table(rows: list[dict]) -> None:
    print("이름        높이 맵     자   오차 (mm)")
    for r in rows:
        print(f"{r['name']:<10} {r['measured_mm']:8.2f} {r['reference_mm']:6.2f} {r['error_mm']:+8.2f}")


def main() -> None:
    rows, errors = [], []
    for name, measured, ref in collect_rows():
        # TODO(빈칸 1): 오차 = 높이 맵으로 잰 값 − 자로 잰 값 (mm). 부호를 남긴다. t13과 같은 계산이고, 변수 이름은 바로 위 for 줄의 measured, ref다.
        error = measured-ref
        if name.startswith("#"):  # center, edge 행은 평균·최대에 넣지 않는다
            errors.append(error)
        rows.append({"name": name, "measured_mm": round(measured, 2), "reference_mm": round(float(ref), 2), "error_mm": round(error, 2)})
    # TODO(빈칸 2): 평균 절대 오차(mm) = 오차 절댓값의 평균. t13과 같다.
    # 사용법: np.abs(배열) → 절댓값 배열, np.mean(배열) → 평균. 예: float(np.mean(np.abs(x - y)))
    mean_abs = float(np.mean(np.abs(errors)))
    max_abs = float(np.max(np.abs(errors)))
    scene_rows = [{"name": name, "measured_mm": round(measured, 2), "reference_mm": round(float(ref), 2), "error_mm": round(measured - ref, 2)}
                  for name, measured, ref in collect_scene_rows()]  # 실물 측정은 평균·최대에 넣지 않고 따로 적는다
    object_rows = [r for r in rows if r["name"].startswith("#")]
    side_rows = [r for r in rows if not r["name"].startswith("#")] + scene_rows  # center, edge, 실물 측정

    print_table(object_rows)
    worst = max(object_rows, key=lambda r: abs(r["error_mm"]))
    print(f"평균 절대 오차 {mean_abs:.2f} mm, 최대 {max_abs:.2f} mm ({worst['name']}), 평균 오차(부호 있음) {float(np.mean(errors)):+.2f} mm")
    noise = read_json("height_summary.json").get("floor_noise_p99_mm")
    if isinstance(noise, (int, float)) and noise > 0:
        print(f"바닥 노이즈 99% {noise:.2f} mm와 견주면: 최대 오차가 {max_abs / noise:.1f}배")
    print(f"자 눈금 {RULER_TICK_MM} mm와 견주면: 최대 오차가 눈금의 {max_abs / RULER_TICK_MM:.1f}배")
    print("읽는 법: 눈금 1배 안쪽이면 자로 잰 값의 한계 안이다. 눈금의 3배보다 크면 높이 맵 쪽 원인을 찾는다.")
    if side_rows:
        print("\n참고: 실물 측정 (평균·최대에 넣지 않는다)")
        print_table(side_rows)
    out = {"day": "D2", "what": "높이 맵으로 잰 물체 높이와 자로 잰 높이의 차이", "unit": "mm", "practice": PRACTICE,
           "n": len(errors), "mean_abs_mm": round(mean_abs, 3), "max_abs_mm": round(max_abs, 3), "rows": rows, "scene_rows": scene_rows}
    (CAP / "mm_error.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"저장: {CAP.as_posix()}/mm_error.json")


if __name__ == "__main__":
    main()
