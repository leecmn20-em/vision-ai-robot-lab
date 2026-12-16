"""D4 실습 — 학습에서 뺀 사진에 model.pt를 돌려 그림으로 본다.

1_export_dataset.py는 x로 뺀 contour나 라벨이 없는 contour가 있는 사진을 통째로 뺐다(맞닿은 물체, 화면 끝에 걸린 물체 등).
이 사진들은 학습에도 검증에도 안 들어갔다. D5의 섞어 놓은 장면에는 이런 물체가 그대로 나온다. 모델이 여기서 무엇을 내는지 본다.
실행: python 3d_excluded.py   (code/D4 폴더에서. model.pt와 dataset이 있어야 한다. 다시 학습하지 않는다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: 사진마다 뺀 이유, 검출 수, 클래스별 검출 수, 가장 낮은 점수
결과: excluded_results 폴더에 사진마다 그림 (보라 선 = 모델이 찾은 것, 글자 = 클래스 번호와 점수)
정답이 다 있지 않은 사진이라 네 수(정검출·오분류·미검출·오검출)는 세지 않는다. 그림을 열어 눈으로 본다.
뺀 사진이 하나도 없으면 완충 사진(학습에도 검증에도 안 쓴 사진)을 대신 쓴다.
"""

import importlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from detector import SCORE_MIN, detect, device, load_model
from photo_dataset import PRACTICE, WORK_DIR, load_photo, load_split, read_json

eval_mod = importlib.import_module("3_evaluate")

SHOT_DIR = WORK_DIR / "d3" if PRACTICE else Path("../D3/captures")  # 원본 컬러 사진이 있는 곳 (1_export_dataset.py와 같다)
OUT_DIR = WORK_DIR / "excluded_results"
PURPLE = (200, 0, 200)


def photos_to_show() -> list[tuple[str, str, np.ndarray]]:
    """[(사진 이름, 뺀 이유, 컬러 사진)]. 뺀 사진이 없으면 완충 사진."""
    shown = []
    for item in read_json("export_report.json")["skipped"]:
        color = cv2.imread(str(SHOT_DIR / f"color_{item['shot'][1:]}.png"))
        if color is not None:
            shown.append((item["shot"], item["reason"], color))
    if shown:
        return shown
    print("뺀 사진이 없어 완충 사진(학습에도 검증에도 안 쓴 사진)을 대신 봅니다.")
    return [(shot, "완충 사진", load_photo(shot)[0]) for shot in load_split()["buffer"]]


def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    shown = photos_to_show()
    if not shown:
        raise SystemExit("뺀 사진도 완충 사진도 없습니다. 이 실습은 건너뜁니다.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"SCORE_MIN {SCORE_MIN} 이상인 검출만 그립니다.")
    for shot, reason, color in shown:
        masks, labels, scores = detect(model, color, dev)
        img = color.copy()
        for mask, label, score in zip(masks, labels, scores):
            eval_mod.outline(img, mask, PURPLE, f"{label} {score:.2f}")
        cv2.imwrite(str(OUT_DIR / f"{shot}.png"), img)
        per_class = ", ".join(f"{classes[k]} {n}" for k, n in sorted(Counter(labels.tolist()).items())) or "없음"
        lowest = f", 가장 낮은 점수 {scores.min():.2f}" if len(scores) else ""
        print(f"{shot} ({reason}): 검출 {len(masks)}개 ({per_class}){lowest}")
    print(f"그림: {OUT_DIR.as_posix()}/ 폴더")


if __name__ == "__main__":
    main()
