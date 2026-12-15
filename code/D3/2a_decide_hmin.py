"""D3 실습 3 — H_MIN 후보마다 우리 조 사진의 덩어리 수가 놓은 물체 수와 맞는지 세고, 맞은 사진이 가장 많은 구간의 가운데를 H_MIN으로 정한다.
실행: python 2a_decide_hmin.py   (code/D3 폴더에서. 2_crop_blobs.py보다 먼저 한다. captures의 사진 전체를 읽고 카메라는 쓰지 않는다)
연습: python 2a_decide_hmin.py sample   (captures/sample 사진을 쓰고 놓은 물체 수는 6개로 본다)
결과: hmin_decision.json (연습은 captures/sample/hmin_decision.json)
- find_objects.py의 H_MIN을 후보 값으로 바꿔 가며 같은 사진에서 물체를 찾는다. MIN_AREA와 그 아래 처리 크기 상수는 그대로다.
- 정한 값은 find_objects.py 맨 위 H_MIN에 직접 적는다. blobs 폴더가 있으면 지우고 2_crop_blobs.py를 실행한다. 라벨링을 시작한 뒤에는 H_MIN을 바꾸지 않는다.
"""

import json
import sys
from pathlib import Path

import cv2

import find_objects as fo
from submit import CLASS_HEIGHT_MM, OBJECTS_PER_SHOT, PLACED_EXCEPTIONS

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제 captures는 건드리지 않는다
SHOT_DIR = Path("captures/sample") if PRACTICE else Path("captures")
CANDIDATES = [float(h) for h in range(2, 21)]  # mm. H_MIN 후보
SAMPLE_PLACED = 6  # 연습 사진은 한 장에 물체 6개를 놓았다 (6번 사진은 맞붙어 5개, 7번 사진은 손까지 7개로 잡힌다)


def count_objects(floor, depths, h_min: float) -> list[int]:
    """H_MIN을 h_min으로 두고 사진마다 찾은 덩어리 수."""
    fo.H_MIN = h_min
    return [len(fo.find_objects(floor, depth)[0]) for depth in depths]


def main() -> None:
    floor = cv2.imread(str(SHOT_DIR / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    paths = sorted(SHOT_DIR.glob("depth_*.tiff"))
    if floor is None or not paths:
        raise SystemExit(f"{SHOT_DIR.as_posix()}에 floor_depth.tiff와 depth 사진이 없습니다. 1_capture_shots.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 2a_decide_hmin.py sample로 연습합니다.")
    if OBJECTS_PER_SHOT is None and not PRACTICE:
        raise SystemExit("submit.py 맨 위 OBJECTS_PER_SHOT에 한 장에 놓은 물체 수를 먼저 넣으세요 (실습 2).")
    placed = [SAMPLE_PLACED if PRACTICE else PLACED_EXCEPTIONS.get(int(p.stem.split("_")[1]), OBJECTS_PER_SHOT) for p in paths]
    depths = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in paths]
    before = fo.H_MIN

    table = []
    for h in CANDIDATES:
        counts = count_objects(floor, depths, h)
        # TODO(빈칸): 덩어리 수 n이 그 사진에 놓은 물체 수 want와 같은 사진을 센다.
        matches = sum(1 for n, want in zip(counts, placed) if n==want)
        table.append((h, matches))
        print(f"H_MIN {h:4.1f} mm: 맞은 사진 {matches:2d}장 / {len(paths)}장  {'#' * matches}")

    best = max(m for _, m in table)
    plateau = [h for h, m in table if m == best]
    lo, hi = plateau[0], plateau[-1]
    if plateau != [h for h in CANDIDATES if lo <= h <= hi]:
        print("주의: 맞은 수가 가장 많은 H_MIN이 이어져 있지 않습니다. 가운데 값이 구간 밖일 수 있으니 표를 보고 직접 고르세요.")
    # TODO(빈칸): 구간의 가운데를 H_MIN으로 정한다 (t05와 같은 식).
    h_min = (plateau[0]+plateau[-1])/2
    h_min = round(h_min * 2) / 2  # 0.5 mm 단위
    lowest = min(CLASS_HEIGHT_MM.values()) if CLASS_HEIGHT_MM else None
    print(f"\n맞은 사진이 가장 많은 구간: {lo:.1f} ~ {hi:.1f} mm ({best}장 / {len(paths)}장). 고른 H_MIN: {h_min:.1f} mm (지금 find_objects.py: {before:.1f} mm)")
    if lowest is not None:
        print(f"가장 낮은 클래스 높이 {lowest} mm" + ("" if h_min < lowest else " 보다 H_MIN이 낮아야 합니다. 구간 안에서 더 낮은 값을 고르세요."))

    out = SHOT_DIR / "hmin_decision.json" if PRACTICE else Path("hmin_decision.json")
    out.write_text(json.dumps({
        "practice": PRACTICE, "shots": len(paths), "h_min_before": before, "plateau_lo": lo, "plateau_hi": hi,
        "matched": best, "h_min_after": h_min, "lowest_class_mm": lowest,
        "table": [{"h_min": h, "matched": m} for h, m in table],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out.as_posix()} 저장. find_objects.py 맨 위 H_MIN을 {h_min:.1f}로 고치고, blobs 폴더를 지운 뒤 2_crop_blobs.py를 실행하세요.")


if __name__ == "__main__":
    main()
