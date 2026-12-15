"""D4 실습 — D3 find_objects.py의 H_MIN을 바꿔 가며, 다시 찾은 contour 수가 D3 라벨과 맞는 사진이 몇 장인지 센다.

실행: python 1b_hmin_sweep.py   (code/D4 폴더에서. 1_export_dataset.py와 같은 ../D3 폴더를 읽고, 아무것도 고치지 않는다)
연습: python 1b_hmin_sweep.py sample
화면: H_MIN마다 맞는 사진 수와 안 맞는 사진 이름. 모든 사진이 맞는 H_MIN 범위와 지금 D3 값.
결과: hmin_sweep.csv (H_MIN, 맞는 사진 수, 전체 사진 수, 안 맞는 사진). D2에서 바닥 노이즈를 쟀으면(../D2/captures/height_summary.json) 그 값도 보여 준다.
H_MIN이 너무 작으면 바닥의 잡음이 contour로 잡히고(실습실 카메라는 노이즈가 작아 0.1 mm 안팎부터), 너무 크면 가장 낮은 물체(예: 판)가 사라진다. 두 경우 모두 contour 수가 라벨과 어긋난다.
"""

import csv
import importlib
import json
import sys
from pathlib import Path

import cv2

from photo_dataset import PRACTICE, WORK_DIR

D3_DIR = Path("../D3")
sys.path.insert(0, str(D3_DIR))
find_module = importlib.import_module("find_objects")
SHOT_DIR = WORK_DIR / "d3" if PRACTICE else D3_DIR / "captures"  # 연습이면 0_make_sample.py가 만든 사진
D3_WORK_DIR = SHOT_DIR if PRACTICE else D3_DIR
VALUES = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 16.0, 20.0]  # mm. 바닥 노이즈(0.07 mm 안팎)와 가장 낮은 물체(15~16 mm) 양쪽 끝을 볼 수 있게 골랐다


def labeled_counts() -> dict[str, int]:
    """사진마다 D3 labels 폴더에 있는 contour 수. x로 뺀 contour나 라벨 없는 contour가 있는 사진은 제외한다."""
    left_out = {p.stem.split("_")[0] for d in ("excluded", "blobs") for p in (D3_WORK_DIR / d).glob("*.npz")}
    counts: dict[str, int] = {}
    for p in (D3_WORK_DIR / "labels").glob("*/*.npz"):
        shot = p.stem.split("_")[0]
        counts[shot] = counts.get(shot, 0) + 1
    return {shot: n for shot, n in counts.items() if shot not in left_out}


def count_objects(shot: str, floor) -> int | None:
    depth = cv2.imread(str(SHOT_DIR / f"depth_{shot[1:]}.tiff"), cv2.IMREAD_UNCHANGED)
    return None if depth is None else len(find_module.find_objects(floor, depth)[0])


def sweep(counts: dict[str, int], floor, values: list[float]) -> list[dict]:
    original = find_module.H_MIN
    rows = []
    try:
        for h in values:
            find_module.H_MIN = h
            bad = [s for s, n in sorted(counts.items()) if count_objects(s, floor) != n]
            rows.append({"h_min": h, "match": len(counts) - len(bad), "total": len(counts), "bad": " ".join(bad)})
    finally:
        find_module.H_MIN = original
    return rows


def d2_noise() -> str:
    path = D3_DIR.parent / "D2" / "captures" / "height_summary.json"
    if not path.exists() and (path.parent / "sample" / path.name).exists():
        path = path.parent / "sample" / path.name  # D2 연습 값은 captures/sample/에 있다
    if not path.exists():
        return ""
    noise = json.loads(path.read_text(encoding="utf-8")).get("floor_noise_p99_mm")
    if noise is None:
        return ""
    return f"D2에서 잰 바닥 노이즈(99%): {noise:.2f} mm. H_MIN이 이 값에 가까우면 바닥 잡음이 contour로 잡힌다. 표에서 맞는 범위의 아래 끝이 이 값의 몇 배인지 본다."


def main() -> None:
    floor = cv2.imread(str(SHOT_DIR / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    counts = labeled_counts() if (D3_WORK_DIR / "labels").is_dir() else {}
    if floor is None or not counts:
        raise SystemExit(f"{SHOT_DIR.as_posix()}/floor_depth.tiff나 {D3_WORK_DIR.as_posix()}/labels의 라벨이 없습니다. D3 라벨링을 먼저 끝내세요.")
    current = find_module.H_MIN
    rows = sweep(counts, floor, sorted({*VALUES, current}))
    print(f"라벨이 있는 사진 {len(counts)}장, 지금 D3 H_MIN = {current} mm")
    print("H_MIN(mm)  맞는 사진 / 전체  안 맞는 사진")
    for r in rows:
        mark = "  <- 지금 값" if r["h_min"] == current else ""
        print(f"{r['h_min']:>9}  {r['match']:>4} / {r['total']:<4}  {r['bad'] or '—'}{mark}")
    ok = [r["h_min"] for r in rows if r["match"] == r["total"]]
    print(f"모든 사진이 맞는 H_MIN: {f'{min(ok)} ~ {max(ok)} mm' if ok else '없음'} (표에서 중간에 빠진 값이 없는지도 본다)")
    note = d2_noise()
    if note:
        print(note)
    WORK_DIR.mkdir(exist_ok=True)
    with open(WORK_DIR / "hmin_sweep.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["h_min", "match", "total", "bad"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
