"""D5 실습 2 더 해 보기 — 검출마다 모델 점수와, 모델 마스크가 depth contour와 겹치는 정도(IoU)를 나란히 놓고 점수가 마스크 정확도를 말해 주는지 본다.

점수는 「이 클래스의 물체가 있다」는 모델의 확신이다. 마스크 경계가 맞는지는 따로 재야 한다. depth contour(D2·D3 방식)를 기준 삼아 둘의 순위가 얼마나 같은지 본다.
SCORE_MIN을 이 실행에서만 0.05로 낮춰 낮은 점수 검출도 보이게 한다(detector.py 파일은 그대로다).
실행: python 2e_score_iou.py         (2_pick_target.py 빈칸 1을 채운 뒤. captures의 장면)
연습: python 2e_score_iou.py sample  (captures/sample의 연습 장면)
결과: 화면에 검출 표(점수 높은 순), score_iou.csv(연습이면 captures/sample)
- IoU: 3_check_with_depth.py와 같다. 가장 많이 겹치는 depth contour와의 IoU이고, IOU_MIN(0.5)을 넘어야 짝이다. 짝이 없는 검출(종이 조각처럼 depth로 안 보이는 물체)은 기준이 없어 순위에서 뺀다.
- 순위 일치: 짝이 있는 검출의 점수 순위와 IoU 순위의 Spearman 상관(−1~1, 1이면 순위가 같다)
- 점수 높음 = HIGH_SCORE 이상, IoU 낮음 = LOW_IOU 미만
"""

import csv
import importlib

import cv2
import numpy as np

import detector

pick = importlib.import_module("2_pick_target")
check = importlib.import_module("3_check_with_depth")  # IoU 계산과 짝 짓는 기준을 그대로 쓴다
find_objects = importlib.import_module("find_objects")
OUT_PATH = pick.OUT_DIR / "score_iou.csv"
LOW_SCORE_MIN = 0.05
HIGH_SCORE, LOW_IOU = 0.9, 0.8


def ranks(x: np.ndarray) -> np.ndarray:
    """작은 값부터 1, 2, … 순위. 같은 값은 평균 순위."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() and rb.std() else float("nan")


def best_iou(o: dict, blob_regions: list[np.ndarray], shape: tuple[int, ...]) -> float:
    mine = check.region(o["contour"], shape)
    return max((check.iou(mine, r) for r in blob_regions), default=0.0)


def note(score: float, iou: float | None) -> str:
    if iou is None:
        return "짝 없음"
    if score >= HIGH_SCORE and iou < LOW_IOU:
        return "점수 높음, IoU 낮음"
    if score < HIGH_SCORE and iou >= LOW_IOU:
        return "점수 낮음, IoU 높음"
    return ""


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    floor = cv2.imread(str(check.FLOOR_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None or floor is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 빈 작업대나 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    detector.SCORE_MIN = LOW_SCORE_MIN  # detect()가 호출할 때 읽는 값이라 이 실행에서만 바뀐다
    dev = detector.device()
    model, _ = detector.load_model(dev)
    masks, labels, scores = detector.detect(model, color, dev)
    blobs, _ = find_objects.find_objects(floor, depth)
    blob_regions = [check.region(b["contour"], depth.shape) for b in blobs]
    rows = []  # [클래스, 점수, IoU 또는 None, 메모]
    for mask, label, score in zip(masks, labels, scores):
        o = pick.measure(mask, depth)
        if o is None:
            continue
        iou = best_iou(o, blob_regions, depth.shape)
        iou = iou if iou > check.IOU_MIN else None
        rows.append([int(label), float(score), iou, note(float(score), iou)])
    print(f"검출 {len(rows)}개 (SCORE_MIN을 {LOW_SCORE_MIN}로 낮춤, 점수 높은 순)")
    print(" #  클래스  점수   IoU  메모")
    for i, (label, score, iou, memo) in enumerate(rows):
        print(f"{i:2d} {label:6d} {score:5.2f} " + (f"{iou:5.2f}" if iou is not None else "    —") + f"  {memo}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "score", "iou", "note"])
        w.writerows([[i, r[0], round(r[1], 2), "" if r[2] is None else round(r[2], 2), r[3]] for i, r in enumerate(rows)])
    matched = [r for r in rows if r[2] is not None]
    if len(matched) >= 3:
        rho = spearman(np.array([r[1] for r in matched]), np.array([r[2] for r in matched]))
        print(f"짝이 있는 {len(matched)}개의 순위 일치(Spearman): {rho:.2f}")
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
