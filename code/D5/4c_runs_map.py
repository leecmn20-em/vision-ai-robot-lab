"""D5 실습 4 더 해 보기 — runs.csv에 쌓인 10회의 목표 물체 자리를 장면 사진 한 장에 찍고, 사진을 3×3 칸으로 나눠 시험하지 않은 칸을 찾는다.

10회가 사진 한쪽에만 몰렸으면 가장자리나 모서리에서 1단계가 되는지는 아직 모르는 것이다.
실행: python 4c_runs_map.py         (실습 4의 10회 시험 뒤. runs.csv와 captures의 마지막 장면)
연습: python 4c_runs_map.py sample  (captures/sample/runs.csv와 연습 장면)
결과: 화면에 회마다 표와 칸별 횟수, captures/runs_map.png(연습이면 captures/sample) — 회 번호를 목표 물체 자리에 쓴다. 목표를 못 찾은 회는 표에만 나온다
"""

import csv
import importlib
import math

import cv2
import numpy as np

pick = importlib.import_module("2_pick_target")  # python 4c_runs_map.py sample이면 captures/sample
ROWS_NAMES, COLS_NAMES = ("위", "가운데", "아래"), ("왼쪽", "가운데", "오른쪽")


def main() -> None:
    if not pick.RUNS_PATH.exists():
        raise SystemExit(f"{pick.RUNS_PATH.as_posix()}가 없습니다. 2_pick_target.py를 여러 번 실행한 뒤에 씁니다.")
    runs = list(csv.DictReader(pick.RUNS_PATH.open(encoding="utf-8")))
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}가 없습니다. 바탕으로 쓸 장면을 찍으세요.")
    h, w = color.shape[:2]
    out = (color * 0.5).astype(np.uint8)
    for k in (1, 2):  # 3×3 칸 경계
        cv2.line(out, (w * k // 3, 0), (w * k // 3, h), (200, 200, 200), 2)
        cv2.line(out, (0, h * k // 3), (w, h * k // 3), (200, 200, 200), 2)
    counts = np.zeros((3, 3), int)
    print(" 회        u       v  가운데에서(px)   Z(mm)  점수  각도(°)")
    for i, r in enumerate(runs):
        if r.get("target_found") != "1":
            print(f"{i:3d}  목표 물체를 못 찾음")
            continue
        u, v = float(r["u"]), float(r["v"])
        counts[min(int(3 * v / h), 2), min(int(3 * u / w), 2)] += 1
        print(f"{i:3d} {u:8.1f} {v:7.1f} {math.hypot(u - w / 2, v - h / 2):14.1f} {float(r['z_mm']):7.1f} {float(r['score']):5.2f} {float(r['angle_deg']):8.1f}")
        cv2.circle(out, (round(u), round(v)), 14, (0, 140, 255), -1)
        cv2.putText(out, str(i), (round(u) + 16, round(v) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    print("칸별 횟수 (위에서 아래, 왼쪽에서 오른쪽)")
    for row_name, row in zip(ROWS_NAMES, counts):
        print(f"  {row_name:3s} " + "  ".join(f"{n:2d}" for n in row))
    empty = [f"{ROWS_NAMES[a]}-{COLS_NAMES[b]}" for a in range(3) for b in range(3) if counts[a, b] == 0]
    print("시험하지 않은 칸:", ", ".join(empty) if empty else "없음")
    path = pick.CAP / "runs_map.png"
    cv2.imwrite(str(path), out)
    print("저장:", path.as_posix())


if __name__ == "__main__":
    main()
