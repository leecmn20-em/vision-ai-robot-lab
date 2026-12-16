"""D5 실습 2 더 해 보기 — 모델 마스크 외곽선과 depth contour를 한 그림에 겹쳐 그려 3_check_with_depth.py의 표를 눈으로 확인한다.

실행: python 2c_check_view.py         (3_check_with_depth.py와 같은 장면, 같은 매칭 기준 IOU_MIN)
연습: python 2c_check_view.py sample  (captures/sample의 연습 장면)
결과: captures/check_view.png(연습이면 captures/sample)
  주황 = 모델 마스크, 하늘색 = 짝이 된 depth contour, 글자 '#번호 IoU'. 빨강 '#번호 none' = 짝이 없는 모델 물체, 흰 점선 = 짝이 없는 depth contour
  번호는 3_check_with_depth.py 표와 같다
"""

import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

check = importlib.import_module("3_check_with_depth")  # python 2c_check_view.py sample이면 captures/sample
ORANGE, SKY, RED, WHITE = (0, 140, 255), (255, 200, 0), (0, 0, 255), (255, 255, 255)  # BGR


def text(img: np.ndarray, s: str, at: tuple[int, int], bgr: tuple[int, int, int]) -> None:
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 5)  # 흰 바탕 글자
    cv2.putText(img, s, at, cv2.FONT_HERSHEY_SIMPLEX, 0.9, bgr, 2)


def dashed(img: np.ndarray, contour: np.ndarray) -> None:
    pts = contour.reshape(-1, 2)
    for k in range(0, len(pts), 2):  # 점을 하나 건너 이어 점선처럼 보이게
        cv2.line(img, tuple(int(x) for x in pts[k]), tuple(int(x) for x in pts[(k + 1) % len(pts)]), WHITE, 3)


def main() -> None:
    depth = cv2.imread(str(check.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    floor = cv2.imread(str(check.FLOOR_PATH), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(check.COLOR_PATH))
    if floor is None or depth is None or color is None:
        raise SystemExit(f"{check.CAP.as_posix()}에 빈 작업대나 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    dev = device()
    model, _ = load_model(dev)
    masks, _, _ = detect(model, color, dev)
    found = [o for o in (check.measure(m, depth) for m in masks) if o is not None]
    blobs, _ = check.find_objects.find_objects(floor, depth)
    regions = [check.region(b["contour"], depth.shape) for b in blobs]

    out = color.copy()
    used = set()
    for i, o in enumerate(found):
        scores = [check.iou(check.region(o["contour"], depth.shape), r) for r in regions]
        j = int(np.argmax(scores)) if scores else -1
        x, y = int(o["u"]) + 12, int(o["v"]) - 12
        cv2.drawContours(out, [o["contour"]], -1, ORANGE, 3)
        if j < 0 or scores[j] <= check.IOU_MIN:
            text(out, f"#{i} none", (x, y), RED)
            continue
        used.add(j)
        cv2.drawContours(out, [blobs[j]["contour"]], -1, SKY, 2)
        text(out, f"#{i} {scores[j]:.2f}", (x, y), ORANGE)
    for j, b in enumerate(blobs):
        if j not in used:
            dashed(out, b["contour"])
    path = check.CAP / "check_view.png"
    cv2.imwrite(str(path), out)
    print(f"모델 물체 {len(found)}개, depth contour {len(blobs)}개, 짝 {len(used)}쌍")
    print("저장:", path.as_posix())


if __name__ == "__main__":
    main()
