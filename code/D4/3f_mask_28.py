"""D4 실습 — 검출 하나가 낸 28×28 마스크 원본을 보고, 그것을 상자 크기로 늘려 붙인 마스크와 정답 마스크를 비교한다. 다시 학습하지 않는다.

실행: python 3f_mask_28.py   (code/D4 폴더에서. 검증용 첫 사진을 쓴다). 다른 사진: python 3f_mask_28.py s014
연습: 명령 끝에 sample
화면: 사진의 검출마다 클래스, 점수, 상자 크기(px), 28×28 한 칸이 원래 사진의 몇 px인지, 정답과 가장 잘 겹친 IoU
결과: mask_28.png — 정답과 가장 잘 겹친 검출 하나를 그린다.
      1: 28×28 원본(물체일 확률 0~1, 흰색일수록 1. 한 칸을 크게 그렸다) 2: 상자 크기로 늘린 확률 3: 0.5에서 자른 모델 마스크(보라)와 정답(초록)
읽는 법: 상자가 클수록 28×28 한 칸이 원래 사진의 여러 px를 맡아 테두리가 뭉툭해진다. 확률이 0.5 근처인 회색 칸이 테두리에 모인다.
"""

import cv2
import numpy as np
import torch

from detector import SCORE_MIN, device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, shot_from_argv

OUT_PATH = WORK_DIR / "mask_28.png"
PURPLE, GREEN = (200, 0, 200), (0, 200, 0)
PAD = 30  # 확대 그림에서 상자 둘레로 더 보여 줄 px


def best_iou(mask: np.ndarray, truths: np.ndarray) -> float:
    return max((float((mask & t).sum() / max((mask | t).sum(), 1)) for t in truths), default=0.0)


@torch.no_grad()
def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    shot = shot_from_argv()
    color, truths, _ = load_photo(shot)
    truths = truths.astype(bool)
    raw = []  # 마스크 마지막 층이 낸 값(검출 수 × 클래스 수 × 28 × 28). 순서가 마지막 검출 순서와 같다
    hook = model.roi_heads.mask_predictor.register_forward_hook(lambda m, i, o: raw.append(o))
    out = model([to_tensor(color, dev)])[0]
    hook.remove()
    keep = (out["scores"] >= SCORE_MIN).nonzero().flatten().tolist()
    if not keep:
        raise SystemExit(f"{shot}에서 SCORE_MIN {SCORE_MIN} 이상 검출이 없습니다. 다른 사진 이름을 주세요.")
    print(f"사진 {shot}: SCORE_MIN {SCORE_MIN} 이상 검출 {len(keep)}개")
    print("검출   클래스          점수   상자(가로×세로 px)   28×28 한 칸   정답과 IoU")
    rows = []
    for i in keep:
        x0, y0, x1, y1 = out["boxes"][i].tolist()
        mask = (out["masks"][i, 0] > 0.5).cpu().numpy()
        v = best_iou(mask, truths)
        rows.append((v, i))
        label = int(out["labels"][i])
        print(f"{i:>4}   {classes.get(label, str(label)):<14} {out['scores'][i]:.2f}   {x1 - x0:5.0f}×{y1 - y0:<5.0f}"
              f"          {(x1 - x0) / 28:4.1f}×{(y1 - y0) / 28:<4.1f} px   {v:.2f}")
    v, i = max(rows)
    label = int(out["labels"][i])
    small = torch.sigmoid(raw[0][i, label]).cpu().numpy()  # 28×28, 클래스 채널 하나 (모델과 같게 sigmoid)
    x0, y0, x1, y1 = [round(c) for c in out["boxes"][i].tolist()]
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    big = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_LINEAR)
    side = 360
    a = cv2.resize(np.uint8(255 * small), (side, side), interpolation=cv2.INTER_NEAREST)
    b = cv2.resize(np.uint8(255 * big), (side, round(side * bh / bw)) if bw >= bh else (round(side * bw / bh), side))
    c = color.copy()
    for m, col in ((truths, GREEN), (out["masks"][i, 0].cpu().numpy()[None] > 0.5, PURPLE)):
        for one in m:
            contours, _ = cv2.findContours(one.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(c, contours, -1, col, 2)
    h, w = color.shape[:2]
    c = c[max(y0 - PAD, 0):min(y1 + PAD, h), max(x0 - PAD, 0):min(x1 + PAD, w)]
    c = cv2.resize(c, (side, round(side * c.shape[0] / c.shape[1])) if c.shape[1] >= c.shape[0] else (round(side * c.shape[1] / c.shape[0]), side))
    tiles = [cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), cv2.cvtColor(b, cv2.COLOR_GRAY2BGR), c]
    tiles = [cv2.copyMakeBorder(t, 0, side - t.shape[0], 0, side - t.shape[1] + 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(str(OUT_PATH), np.hstack(tiles))
    print(f"그림: {OUT_PATH.as_posix()}  (검출 {i}, IoU {v:.2f}. 1 = 28×28 원본, 2 = 상자 크기로 늘림, 3 = 모델(보라)과 정답(초록))")
    gray = int(((small > 0.2) & (small < 0.8)).sum())
    print(f"28×28 칸 중 확률 0.2~0.8(물체인지 애매한 칸): {gray}칸 / 784칸")


if __name__ == "__main__":
    main()
