"""D5 실습 1 — 같은 물체를 두 번 찾은 검출을 보고, detector.py가 그중 무엇을 지우는지 확인한다.

모델은 클래스마다 상자(box)가 많이 겹친(IoU 0.5 이상) 검출만 지운다. 한 물체를 두 클래스로 찾거나, 같은 클래스라도 작은 상자가 큰 상자 안에 들어가 IoU가 낮으면 둘 다 남는다.
detector.py의 detect()는 SCORE_MIN 아래를 버린 뒤, 마스크가 작은 쪽 넓이의 DUP_OVERLAP(0.5) 이상 겹치는 검출 중 점수 낮은 쪽을 지운다.
이 스크립트는 SCORE_LOW(0.05)까지 낮춰 모델이 낸 검출을 모두 보고, 겹친 쌍마다 겹침 비율과 지워지는 쪽을 보여 준다.
겹침 비율 = 두 마스크가 겹친 픽셀 수 ÷ 작은 마스크의 픽셀 수. 작은 마스크가 큰 마스크 안에 다 들어가면 1이다.
실행: python 1e_duplicates.py          (빈칸 1개를 채운 뒤. t18_overlap_ratio.py와 같은 줄이다. captures의 장면)
연습: python 1e_duplicates.py sample   (captures/sample의 연습 장면)
결과: 화면에 겹친 쌍 표와 DUP_OVERLAP별 남는 수, dup_pairs.csv, captures/dup.png (연습이면 captures/sample)
      dup.png: 초록 = detect()가 남기는 검출, 빨강 = 겹쳐서 지우는 검출(SCORE_MIN 이상인 것만 그린다)
"""

import csv
import importlib

import cv2
import numpy as np
import torch

from detector import DUP_OVERLAP, SCORE_MIN, device, load_model, to_tensor

pick = importlib.import_module("2_pick_target")  # 장면 경로(CAP)와 결과 폴더(OUT_DIR)를 같이 쓴다

SCORE_LOW = 0.05  # 이 점수까지 낮춰 모델이 낸 검출을 본다. detector.py의 SCORE_MIN은 바꾸지 않는다
SHOW_MIN = 0.1  # 겹침 비율이 이보다 작은 쌍은 표에 넣지 않는다(맞닿은 물체 경계의 몇 픽셀)
SWEEP = (0.3, 0.5, 0.8)  # 남는 수를 비교할 DUP_OVERLAP 값
CSV_PATH = pick.OUT_DIR / "dup_pairs.csv"
PNG_PATH = pick.CAP / "dup.png"


def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """두 bool 마스크의 겹침 비율 = 겹친 픽셀 수 ÷ 작은 마스크의 픽셀 수. 빈 마스크가 있으면 0."""
    smaller = min(int(a.sum()), int(b.sum()))
    if smaller == 0:
        return 0.0
    # TODO(빈칸): 두 마스크가 모두 True인 픽셀 수를 smaller로 나눈다.
    # 사용법: bool 배열 a & b는 둘 다 True인 칸만 True다. .sum()은 True 개수를 센다.
    return float(____)


@torch.no_grad()
def raw_detect(color: np.ndarray):
    """SCORE_LOW 이상인 검출 전부. (마스크들, 클래스들, 점수들), 점수 높은 순. 겹친 검출을 지우지 않는다."""
    dev = device()
    model, _ = load_model(dev)
    out = model([to_tensor(color, dev)])[0]
    keep = out["scores"] >= SCORE_LOW
    masks = (out["masks"][keep, 0] > 0.5).cpu().numpy()
    return masks, out["labels"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy()


def survivors(masks: np.ndarray, scores: np.ndarray, limit: float) -> list[int]:
    """SCORE_MIN 이상 중 detect()와 같은 순서로 겹친 검출을 지우고 남는 번호들."""
    kept: list[int] = []
    for i in range(len(masks)):
        if scores[i] >= SCORE_MIN and not any(overlap_ratio(masks[i], masks[j]) >= limit for j in kept):
            kept.append(i)
    return kept


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    masks, labels, scores = raw_detect(color)
    kept = survivors(masks, scores, DUP_OVERLAP)
    pairs = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            r = overlap_ratio(masks[i], masks[j])
            if r >= SHOW_MIN:
                if scores[j] < SCORE_MIN:
                    fate = "SCORE_MIN 아래"
                elif j in kept:
                    fate = "둘 다 남음"
                else:
                    fate = f"#{j} 지움"
                pairs.append([i, j, int(labels[i]), int(labels[j]), round(float(scores[i]), 2), round(float(scores[j]), 2), round(r, 2), fate])
    above = int((scores >= SCORE_MIN).sum())
    print(f"검출 {len(masks)}개 (점수 {SCORE_LOW} 이상), 그중 SCORE_MIN {SCORE_MIN} 이상 {above}개, detect()가 남기는 것 {len(kept)}개")
    print("  #i   #j  클래스i  클래스j  점수i  점수j  겹침  결과")
    for p in pairs:
        print(f"{p[0]:4d} {p[1]:4d} {p[2]:8d} {p[3]:8d} {p[4]:6.2f} {p[5]:6.2f} {p[6]:5.2f}  {p[7]}")
    if not pairs:
        print("  겹친 쌍 없음")
    print("DUP_OVERLAP별 남는 수 (SCORE_MIN 이상 중): " + ", ".join(f"{t} → {len(survivors(masks, scores, t))}개" for t in SWEEP)
          + f", 지우지 않으면 → {above}개")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["i", "j", "class_i", "class_j", "score_i", "score_j", "overlap", "result"])
        wr.writerows(pairs)
    out = color.copy()
    for i in range(len(masks)):
        if scores[i] < SCORE_MIN:
            continue
        line = (0, 170, 0) if i in kept else (0, 0, 230)
        contours, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, line, 4 if i in kept else 2)
    cv2.imwrite(str(PNG_PATH), out)
    print("저장:", CSV_PATH.as_posix(), PNG_PATH.as_posix())


if __name__ == "__main__":
    main()
