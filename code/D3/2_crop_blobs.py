"""D3 실습 3 — 찍은 사진마다 물체 contour를 찾아, contour 하나를 npz 파일 하나로 잘라 저장한다.
실행: python 2_crop_blobs.py   (code/D3 폴더에서. 같은 폴더의 find_objects.py를 가져온다)
연습: python 2_crop_blobs.py sample   (카메라 없이. python 0_make_sample.py가 만든 captures/sample의 사진을 쓰고, contour도 captures/sample/blobs에 저장한다)
결과: blobs/s000_0.npz, blobs/s000_1.npz, ...  (s사진번호_contour번호)
- 이미 자른 사진은 건너뛴다. 사진을 더 찍은 뒤 다시 실행하면 새 사진만 자른다.
- contour 찾기는 find_objects.py(D2 완성본)를 그대로 쓴다. H_MIN, MIN_AREA는 그 파일 맨 위에서 고친다.

npz 파일 안에 든 것 (D3 3_label_blobs.py·4_review_labels.py와 D4 1_export_dataset.py가 읽는다):
  color       잘라 낸 컬러 (BGR, uint8)
  height      잘라 낸 높이 맵 (mm, float32, 빈 픽셀은 0)
  mask        잘라 낸 contour 영역 (contour 255, 나머지 0)
  shot        사진 번호
  u, v, z, height_mm, angle, area   find_objects가 구한 값 (D2 물체 표와 같다)
  long_side, short_side             minAreaRect의 긴 변·짧은 변 (px)
  edge        contour가 화면 가장자리에 닿았으면 True
"""

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from find_objects import find_objects
from submit import OBJECTS_PER_SHOT, placed_count

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제로 찍은 captures와 blobs, labels, excluded는 건드리지 않는다
SHOT_DIR = Path("captures/sample") if PRACTICE else Path("captures")
WORK_DIR = SHOT_DIR if PRACTICE else Path(".")  # blobs, labels, excluded 폴더가 있는 곳
OUT_DIR = WORK_DIR / "blobs"
DONE_DIRS = [OUT_DIR, WORK_DIR / "labels", WORK_DIR / "excluded"]  # 라벨을 붙여 옮긴 contour도 이미 자른 것으로 본다
MARGIN = 10  # px. contour 둘레에 이만큼 더 잘라 둔다


def cropped_shots() -> set[str]:
    """이미 자른 사진 이름(s000 등)."""
    return {p.name.split("_")[0] for d in DONE_DIRS for p in d.rglob("*.npz")}


def report_mismatch() -> None:
    """contour 수가 놓은 물체 수와 다른 사진 수와 그 사진 번호(앞 3장). 연습 사진은 놓은 수를 몰라 세지 않는다."""
    if PRACTICE:
        return
    if OBJECTS_PER_SHOT is None:
        print("submit.py 맨 위 OBJECTS_PER_SHOT을 넣으면 contour 수가 놓은 물체 수와 다른 사진을 센다 (실습 2)")
        return
    counts = Counter(p.name.split("_")[0] for d in DONE_DIRS for p in d.rglob("*.npz"))
    shots = sorted(p.stem.split("_")[1] for p in SHOT_DIR.glob("depth_*.tiff"))
    diff = [s for s in shots if counts[f"s{s}"] != placed_count(int(s))]
    print(f"contour 수가 놓은 물체 수와 다른 사진 {len(diff)}장 / 전체 {len(shots)}장 {diff[:3]}")


def crop_shot(shot: str, floor: np.ndarray, depth: np.ndarray, color: np.ndarray) -> int:
    """사진 한 장의 contour를 모두 잘라 저장하고, contour 수를 돌려준다."""
    valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)
    height = np.where(valid, floor - depth, 0).astype(np.float32)
    objects, _ = find_objects(floor, depth)
    rows, cols = depth.shape
    for k, o in enumerate(objects):
        x, y, w, h = cv2.boundingRect(o["contour"])
        x0, y0 = max(x - MARGIN, 0), max(y - MARGIN, 0)
        x1, y1 = min(x + w + MARGIN, cols), min(y + h + MARGIN, rows)
        region = np.zeros(depth.shape, np.uint8)
        cv2.drawContours(region, [o["contour"]], -1, 255, cv2.FILLED)
        # TODO(빈칸): color에서 x0~x1, y0~y1 사각형만 잘라 낸다. 영상은 [행(y), 열(x)] 순서로 가리킨다.
        color_crop = color[y0:y1, x0:x1]
        if color_crop.shape[:2] != region[y0:y1, x0:x1].shape:
            for stale in OUT_DIR.glob(f"{shot}_*.npz"):  # 잘못 잘린 파일이 남으면 다음 실행이 이 사진을 이미 자른 것으로 보고 건너뛴다
                stale.unlink()
            raise SystemExit(f"{shot}: color 자른 크기가 mask와 다릅니다. color[행(y), 열(x)] 순서(y0:y1, x0:x1)로 썼는지 보고, 고친 뒤 다시 실행하세요. 이 사진의 잘못 잘린 파일은 지웠습니다. 앞 사진 파일이 blobs 폴더에 남아 있으면 blobs 폴더를 지우고 실행하세요.")
        _, (rw, rh), _ = o["rect"]
        np.savez_compressed(
            OUT_DIR / f"{shot}_{k}.npz",
            color=color_crop,
            height=height[y0:y1, x0:x1],
            mask=region[y0:y1, x0:x1],
            shot=int(shot[1:]),
            u=o["u"],
            v=o["v"],
            z=o["z"],
            height_mm=o["height"],
            angle=o["angle"],
            area=o["area"],
            long_side=max(rw, rh),
            short_side=min(rw, rh),
            edge=x == 0 or y == 0 or x + w == cols or y + h == rows,
        )
    return len(objects)


def main() -> None:
    floor = cv2.imread(str(SHOT_DIR / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if floor is None:
        how = "python 0_make_sample.py를 먼저 실행하세요" if PRACTICE else "1_capture_shots.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 2_crop_blobs.py sample로 연습합니다"
        raise SystemExit(f"{(SHOT_DIR / 'floor_depth.tiff').as_posix()}가 없습니다. {how}. 터미널이 code/D3 폴더(cd code/D3)인지도 확인하세요.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = cropped_shots()
    total = 0
    for depth_path in sorted(SHOT_DIR.glob("depth_*.tiff")):
        number = depth_path.stem.split("_")[1]  # depth_003.tiff -> 003
        shot = f"s{number}"
        if shot in done:
            continue
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(SHOT_DIR / f"color_{number}.png"))
        if depth is None or color is None or depth.shape != floor.shape or color.shape[:2] != depth.shape:
            print(f"{shot}: 컬러·depth 파일이 없거나 크기가 다릅니다. 건너뜁니다.")
            continue
        n = crop_shot(shot, floor, depth, color)
        print(f"{shot}: contour {n}개")
        total += n
    print(f"새로 자른 contour: {total}개 ({OUT_DIR.as_posix()} 폴더)")
    if total == 0 and done:
        print(f"이미 자른 사진은 건너뜁니다. 빈칸이나 H_MIN을 고쳐 다시 자르려면 {OUT_DIR.as_posix()} 폴더를 지우고 다시 실행하세요.")
    report_mismatch()


if __name__ == "__main__":
    main()
