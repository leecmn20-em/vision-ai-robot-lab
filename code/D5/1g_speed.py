"""D5 실습 1 더 해 보기 — 모델이 보는 사진 크기를 줄이면 검출이 얼마나 빨라지고, 언제부터 물체를 놓치는지 본다.

torchvision Mask R-CNN은 넣은 사진을 짧은 변 800 px로 바꿔서 본다(model.transform.min_size). 1280 × 1024 사진은 800 × 1000으로 줄어든다.
그래서 사진을 미리 줄여 넣어도 모델 안에서 다시 800으로 늘어나 빨라지지 않는다. 이 스크립트는 그 값(짧은 변)을 바꿔 가며 잰다.
결과의 마스크와 중심은 모델이 원래 사진 크기로 되돌려 주므로, 크기마다 찾은 물체를 800의 결과와 바로 짝지을 수 있다.
실행: python 1g_speed.py          (captures의 장면. 빈칸 없음)
연습: python 1g_speed.py sample   (captures/sample의 연습 장면)
결과: 화면에 크기마다 평균 시간(ms)·찾은 수·800과 짝, speed.csv (연습이면 captures/sample). detector.py와 다른 파일은 바꾸지 않는다
시간은 크기마다 한 번 먼저 돌려 GPU를 준비시킨 뒤 REPEAT번 잰 평균이다. CPU면 몇 초씩 걸린다.
"""

import csv
import importlib
import time

import cv2
import numpy as np
import torch

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # 장면 경로(CAP)와 결과 폴더(OUT_DIR)를 같이 쓴다

SIZES = (800, 600, 400, 300, 200)  # 모델이 보는 짧은 변(px). 800이 기본값
REPEAT = 3  # 크기마다 시간을 재는 횟수
MATCH_PX = 20  # 800의 중심에서 이 안이면 같은 물체(px)
CSV_PATH = pick.OUT_DIR / "speed.csv"


def centers(masks: np.ndarray, labels: np.ndarray) -> list[tuple[float, float, int]]:
    out = []
    for m, c in zip(masks, labels):
        vs, us = np.nonzero(m)
        if us.size:
            out.append((float(us.mean()), float(vs.mean()), int(c)))
    return out


def timed(model, color: np.ndarray, dev: torch.device):
    """(평균 ms, 마지막 결과)."""
    result = detect(model, color, dev)  # GPU 준비
    total = 0.0
    for _ in range(REPEAT):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        result = detect(model, color, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()  # GPU 계산이 끝날 때까지 기다려야 시간이 맞다
        total += time.perf_counter() - t
    return 1000 * total / REPEAT, result


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    dev = device()
    model, _ = load_model(dev)
    base_max = model.transform.max_size  # 긴 변 상한(1333). 짧은 변과 같은 비율로 줄인다
    rows, base = [], None
    print(f"사진 {color.shape[1]} × {color.shape[0]} px, {dev.type}, 크기마다 {REPEAT}번 평균")
    print("짧은 변  시간(ms)  찾은 수  800과 짝  놓친 클래스")
    for s in SIZES:
        model.transform.min_size = (s,)
        model.transform.max_size = round(base_max * s / 800)
        ms, (masks, labels, _) = timed(model, color, dev)
        found = centers(masks, labels)
        if base is None:
            base = found
        matched = [b for b in base if any(np.hypot(f[0] - b[0], f[1] - b[1]) <= MATCH_PX and f[2] == b[2] for f in found)]
        missed = sorted(b[2] for b in base if b not in matched)
        rows.append([s, round(ms, 1), len(found), len(matched), " ".join(map(str, missed))])
        print(f"{s:6d} {ms:9.1f} {len(found):8d} {len(matched):9d}  {' '.join(map(str, missed)) or '-'}")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["min_size", "ms", "found", "matched_800", "missed_classes"])
        wr.writerows(rows)
    print("저장:", CSV_PATH.as_posix())


if __name__ == "__main__":
    main()
