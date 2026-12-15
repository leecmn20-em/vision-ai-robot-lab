"""D5 실습: 모델로 구한 (u, v, Z, 각도)를 D2 depth 방식(find_objects)으로 구한 값과 비교한다.

같은 장면에서 두 방법의 값이 비슷하면 모델 마스크에서 값을 제대로 구한 것이다.
실행: python 3_check_with_depth.py   (2_pick_target.py의 빈칸 1을 채운 뒤)
연습: python 3_check_with_depth.py sample   (captures/sample의 연습 장면을 쓰고, depth_check.csv도 captures/sample 폴더에 쓴다)
필요: captures/floor_depth.tiff(빈 작업대), captures/scene_color.png, captures/scene_depth.tiff, model.pt
매칭: 모델 마스크와 depth contour가 IOU_MIN을 넘게 겹치면 같은 물체로 본다 (IOU_MIN 값은 D4 3_evaluate.py와 같다).
차이 = 모델 값 − depth 값. 각도 차이는 −90°~90°로 맞춘다(긴 변 방향은 180° 돌려도 같다).
결과: 화면에 비교 표, depth_check.csv(같은 표, 실행할 때마다 덮어쓴다. 제출 파일. 연습이면 captures/sample 폴더 안)
원처럼 돌려도 모양이 같은 물체는 각도가 정해지지 않아 각도 차이가 커도 틀린 것이 아니다.
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

_pick_target = importlib.import_module("2_pick_target")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다
CAP, OUT_DIR, PRACTICE = _pick_target.CAP, _pick_target.OUT_DIR, _pick_target.PRACTICE  # python 3_check_with_depth.py sample이면 captures/sample
COLOR_PATH, DEPTH_PATH, measure = _pick_target.COLOR_PATH, _pick_target.DEPTH_PATH, _pick_target.measure

find_objects = importlib.import_module("find_objects")  # 2_pick_target.py가 ../D3를 경로에 넣었다. 조 값(H_MIN, MIN_AREA) 그대로
FLOOR_PATH = CAP / "floor_depth.tiff"
IOU_MIN = 0.5
CHECK_PATH = OUT_DIR / "depth_check.csv"


def region(contour: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(shape[:2], np.uint8)
    cv2.drawContours(out, [contour], -1, 1, cv2.FILLED)
    return out > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def main() -> None:
    floor = cv2.imread(str(FLOOR_PATH), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(COLOR_PATH))
    if floor is None or depth is None or color is None:
        how = "python 0_make_sample.py 번호를 먼저 실행하세요" if PRACTICE else "1_capture_scene.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 3_check_with_depth.py sample로 연습합니다"
        raise SystemExit(f"{CAP.as_posix()} 폴더에 빈 작업대나 장면이 없습니다. {how}. 터미널이 code/D5 폴더인지도 확인하세요.")
    if floor.shape != depth.shape or color.shape[:2] != depth.shape:
        raise SystemExit("영상 크기가 서로 다릅니다. 강사에게 알려 주세요.")

    dev = device()
    model, _ = load_model(dev)
    masks, labels, _ = detect(model, color, dev)
    found = [(int(label), measure(mask, depth)) for mask, label in zip(masks, labels)]
    found = [(label, o) for label, o in found if o is not None]
    blobs, _ = find_objects.find_objects(floor, depth)
    blob_regions = [region(b["contour"], depth.shape) for b in blobs]
    print(f"모델 물체 {len(found)}개, depth contour {len(blobs)}개  (H_MIN={find_objects.H_MIN} mm, MIN_AREA={find_objects.MIN_AREA} px)")
    print(" #  클래스   IoU     Δu     Δv  ΔZ(mm)  Δ각도(°)")

    used = set()
    rows = []  # depth_check.csv에 저장할 줄. 매칭이 없으면 IoU 뒤 칸이 빈다
    for i, (label, o) in enumerate(found):
        mine = region(o["contour"], depth.shape)
        scores = [iou(mine, r) for r in blob_regions]
        j = int(np.argmax(scores)) if scores else -1
        if j < 0 or scores[j] <= IOU_MIN:
            rows.append([i, label])
            print(f"{i:2d} {label:6d}  매칭 없음: depth로는 물체가 아닌 곳 (오검출이거나 H_MIN보다 낮은 물체)")
            continue
        used.add(j)
        b = blobs[j]
        d_angle = (o["angle"] - b["angle"] + 90) % 180 - 90
        rows.append([i, label, round(scores[j], 2), round(o["u"] - b["u"], 1), round(o["v"] - b["v"], 1), round(o["z"] - b["z"], 1), round(d_angle, 1)])
        print(f"{i:2d} {label:6d} {scores[j]:5.2f} {o['u'] - b['u']:6.1f} {o['v'] - b['v']:6.1f} {o['z'] - b['z']:7.1f} {d_angle:9.1f}")
    with open(CHECK_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "iou", "du", "dv", "dz_mm", "dangle_deg"])
        w.writerows(rows)
    missed = len(blobs) - len(used)
    if missed:
        print(f"모델 물체와 매칭되지 않은 depth contour: {missed}개 (미검출이거나 학습하지 않은 물체)")


if __name__ == "__main__":
    main()
