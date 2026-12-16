"""D4 실습 — 짝지은 물체마다 모델 마스크의 중심과 긴 변 각도가 정답 마스크와 얼마나 다른지 잰다.

D5의 2_pick_target.py는 모델 마스크를 감싼 가장 작은 회전 사각형(minAreaRect)의 중심 (u, v)와 긴 변 각도를 로봇 목표로 넘긴다.
IoU가 IOU_MIN을 넘어 정검출로 센 물체도 중심이 몇 px 어긋나 있으면 로봇은 그만큼 빗나간 자리로 간다. 여기서는 그 어긋남을 같은 계산으로 잰다.
실행: python 3c_mask_center.py   (code/D4 폴더에서. model.pt와 dataset이 있어야 한다. 다시 학습하지 않는다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: 클래스마다 짝지은 물체 수, 중심 오차(평균·최대 px와 mm), 각도 오차(평균·최대 °)
결과: mask_center.csv (물체 하나마다 한 줄), center 폴더에 검증용 사진마다 그림(초록 = 정답 마스크의 사각형과 중심, 빨강 = 모델 마스크의 사각형과 중심)
mm = px × (카메라에서 물체 윗면까지 거리 mm ÷ FX). 거리는 D3 depth 사진의 정답 마스크 안 중앙값이다. depth 사진이 없으면 mm 칸은 비운다.
각도는 긴 변이 짧은 변의 LONG_RATIO배 이상인 물체만 잰다. 정사각형이나 원은 긴 변이 정해지지 않아 각도가 사진마다 아무 값이나 나온다.
"""

import csv
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

from detector import detect, device, load_model
from photo_dataset import PRACTICE, WORK_DIR, load_photo, load_split

D3_DIR = Path("../D3")
sys.path.insert(0, str(D3_DIR))  # D3 폴더의 파일을 가져온다
find_mod = importlib.import_module("find_objects")
eval_mod = importlib.import_module("3_evaluate")

SHOT_DIR = WORK_DIR / "d3" if PRACTICE else D3_DIR / "captures"  # depth 사진이 있는 곳 (1_export_dataset.py와 같다)
OUT_DIR = WORK_DIR / "center"
CSV_PATH = WORK_DIR / "mask_center.csv"
LONG_RATIO = 1.2  # 긴 변 ÷ 짧은 변이 이 값 미만이면 각도를 재지 않는다
GREEN, RED = (0, 160, 0), (0, 0, 220)


def rect_of(mask: np.ndarray):
    """마스크의 가장 큰 조각을 감싼 가장 작은 회전 사각형 ((u, v), (w, h), 각도). D5의 measure()와 같은 계산이다."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.minAreaRect(max(contours, key=cv2.contourArea))


def long_angle(rect) -> float | None:
    """긴 변 각도(−90°~90°). 긴 변이 짧은 변의 LONG_RATIO배 미만이면 None."""
    _, (w, h), angle = rect
    if min(w, h) <= 0 or max(w, h) < LONG_RATIO * min(w, h):
        return None
    return find_mod.long_side_angle(w, h, angle)


def angle_gap(a: float | None, b: float | None) -> float | None:
    """두 긴 변 각도의 차이(0°~90°). 긴 변은 180° 돌려도 같은 방향이라 −89°와 89°의 차이는 2°다."""
    if a is None or b is None:
        return None
    d = abs(a - b) % 180
    return min(d, 180 - d)


def read_depth(shot: str, shape: tuple) -> np.ndarray | None:
    """D3 depth 사진(mm). 없거나 크기가 다르면 None."""
    depth = cv2.imread(str(SHOT_DIR / f"depth_{shot[1:]}.tiff"), cv2.IMREAD_UNCHANGED)
    return depth if depth is not None and depth.shape == shape else None


def mm_per_px(depth: np.ndarray | None, mask: np.ndarray) -> float | None:
    """이 물체 윗면에서 1 px이 몇 mm인지. depth 사진이 없거나 마스크 안에 값이 없으면 None."""
    if depth is None:
        return None
    values = depth[mask]
    values = values[np.isfinite(values) & (values > 0)]
    return float(np.median(values)) / find_mod.FX if len(values) else None


def draw_rect(img: np.ndarray, rect, color: tuple) -> None:
    cv2.drawContours(img, [cv2.boxPoints(rect).astype(np.int32)], -1, color, 2)
    cv2.drawMarker(img, (round(rect[0][0]), round(rect[0][1])), color, cv2.MARKER_CROSS, 16, 2)


def measure_photo(model, dev, shot: str) -> tuple[np.ndarray, list[dict]]:
    """검증용 사진 한 장에서 짝지은 물체마다 한 줄을 만들고 그림을 그린다."""
    color, true_masks, true_labels = load_photo(shot)
    true_masks = true_masks.astype(bool)
    masks, labels, _ = detect(model, color, dev)
    depth = read_depth(shot, color.shape[:2])
    img, rows = color.copy(), []
    for p, (t, v) in eval_mod.match(masks, true_masks).items():
        true_rect, pred_rect = rect_of(true_masks[t]), rect_of(masks[p])
        px = float(np.hypot(pred_rect[0][0] - true_rect[0][0], pred_rect[0][1] - true_rect[0][1]))
        scale = mm_per_px(depth, true_masks[t])
        gap = angle_gap(long_angle(true_rect), long_angle(pred_rect))
        rows.append({
            "shot": shot,
            "true_class": int(true_labels[t]),
            "pred_class": int(labels[p]),
            "iou": round(v, 3),
            "center_px": round(px, 2),
            "center_mm": None if scale is None else round(px * scale, 2),
            "angle_deg": None if gap is None else round(gap, 1),
        })
        draw_rect(img, true_rect, GREEN)
        draw_rect(img, pred_rect, RED)
        org = (round(pred_rect[0][0]) + 12, round(pred_rect[0][1]) - 12)
        cv2.putText(img, f"{px:.1f}px", org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(img, f"{px:.1f}px", org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img, rows


def mean_max(values: list[float], unit: str, digits: int) -> str:
    """'평균 1.2 / 최대 3.4 px'. 값이 없으면 '—'."""
    if not values:
        return "—"
    return f"평균 {np.mean(values):.{digits}f} / 최대 {max(values):.{digits}f} {unit}"


def summary_line(name: str, rows: list[dict]) -> str:
    def column(key: str) -> list[float]:
        return [r[key] for r in rows if r[key] is not None]

    return "\t".join([
        name,
        str(len(rows)),
        mean_max(column("center_px"), "px", 1),
        mean_max(column("center_mm"), "mm", 2),
        mean_max(column("angle_deg"), "°", 1),
    ])


def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for shot in load_split()["val"]:
        img, photo_rows = measure_photo(model, dev, shot)
        cv2.imwrite(str(OUT_DIR / f"{shot}.png"), img)
        rows += photo_rows
    if not rows:
        raise SystemExit("짝지은 물체가 없습니다. python 3_evaluate.py로 정검출이 있는지 먼저 보세요.")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: "" if v is None else v for k, v in r.items()} for r in rows)

    print("클래스\t물체\t중심 오차\t중심 오차(mm)\t긴 변 각도 오차")
    for k, name in classes.items():
        print(summary_line(name, [r for r in rows if r["true_class"] == k]))
    print(summary_line("전체", rows))
    worst = max(rows, key=lambda r: r["center_px"])
    mm = "" if worst["center_mm"] is None else f" = {worst['center_mm']} mm"
    print(f"중심이 가장 어긋난 물체: {worst['shot']} {classes[worst['true_class']]}  {worst['center_px']} px{mm}  (IoU {worst['iou']})")
    print(f"저장: {CSV_PATH.as_posix()}, 그림 {OUT_DIR.as_posix()}/ 폴더 (초록 = 정답, 빨강 = 모델)")


if __name__ == "__main__":
    main()
