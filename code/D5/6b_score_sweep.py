"""D5 실습 5 더 해 보기 — 보관한 장면마다 모델을 한 번 돌리고, SCORE_MIN 여러 값에서 찾은 물체 수와 목표 물체를 한 표로 본다.

detector.py의 SCORE_MIN을 고쳐 가며 여러 번 돌리는 일을 한 번에 한다. 조 설정(detector.py의 SCORE_MIN)은 바꾸지 않는다.
점수가 높은 검출이 늘 먼저 남으므로, 낮은 문턱으로 한 번 찾고 점수로 거른 결과는 그 문턱으로 다시 돌린 결과와 같다.
실행: python 6b_score_sweep.py             (scenes/의 모든 장면. 7_keep_scene.py save로 보관한 것)
      python 6b_score_sweep.py 이름 이름 …  (고른 장면만)
결과: 화면에 장면 × SCORE_MIN 표, score_sweep.csv
목표 물체는 2_pick_target.py와 같이 클래스가 TARGET인 것 중 점수가 가장 높은 것이다.
"""

import csv
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

import detector

pick = importlib.import_module("2_pick_target")
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
SCENES = Path("scenes")
OUT_PATH = Path("score_sweep.csv")


def read(path: Path, flags: int) -> np.ndarray | None:
    """한글 폴더 이름(scenes/연습_기준)도 읽는다. cv2.imread는 한글 경로를 못 읽는다."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags) if path.exists() else None


def sweep(model, dev, scene: Path) -> list[list]:
    color = read(scene / "scene_color.png", cv2.IMREAD_COLOR)
    depth = read(scene / "scene_depth.tiff", cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        return []
    masks, labels, scores = detector.detect(model, color, dev)
    rows = []
    for t in THRESHOLDS:
        keep = [i for i in range(len(scores)) if scores[i] >= t]
        targets = [i for i in keep if int(labels[i]) == pick.TARGET]
        row = [scene.name, t, len(keep)]
        if targets:
            best = max(targets, key=lambda i: scores[i])
            o = pick.measure(masks[best], depth)
            row += [round(float(scores[best]), 2)] + ([round(o["u"], 1), round(o["v"], 1)] if o else ["", ""])
        rows.append(row)
    return rows


def main() -> None:
    names = sys.argv[1:]
    scenes = [SCENES / n for n in names] if names else sorted(p for p in SCENES.glob("*") if p.is_dir())
    if not scenes:
        raise SystemExit("scenes/에 보관한 장면이 없습니다. python 7_keep_scene.py save 이름")
    detector.SCORE_MIN = min(THRESHOLDS)  # 이 실행에서만 낮춘다. detector.py 파일은 그대로다
    dev = detector.device()
    model, _ = detector.load_model(dev)
    print("장면          SCORE_MIN  물체 수  목표 점수       u       v")
    rows = []
    for scene in scenes:
        got = sweep(model, dev, scene)
        if not got:
            print(f"{scene.name:12s} 장면 파일이 없음")
        for name, t, n, *target in got:
            print(f"{name:12s} {t:9.1f} {n:8d}  " + (f"{target[0]:8.2f} {target[1]:7} {target[2]:7}" if target else "목표 없음"))
        rows += got
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "score_min", "found", "target_score", "u", "v"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
