"""D4 실습 — RPN(후보 상자를 내는 부분)이 앵커 수십만 개에서 고른 후보 상자와, 그중 끝까지 남은 검출을 사진 한 장에서 비교한다. 다시 학습하지 않는다.

실행: python 2e_rpn_proposals.py   (code/D4 폴더에서. 검증용 첫 사진을 쓴다). 다른 사진: python 2e_rpn_proposals.py s014
연습: 명령 끝에 sample
화면: 단계마다 앵커 수(특징 맵 세로 × 가로 × 비율 3)와 합계, RPN이 남긴 후보 수, 정답 물체마다 IoU 0.5 이상으로 겹친 후보 수와
      가장 잘 겹친 후보의 IoU, SCORE_MIN 이상 마지막 검출 수
결과: rpn_proposals.png (왼쪽: 물체일 점수가 높은 후보 TOP개(노랑), 오른쪽: 마지막 검출(보라)과 정답(초록))
읽는 법: 앵커 → 후보 → 검출로 갈수록 수가 크게 준다. 정답 물체마다 겹친 후보가 여러 개 있어야 그중 하나를 다듬어 검출로 낸다.
      겹친 후보가 0개인 물체는 뒤 단계가 찾을 수 없다 = 미검출.
"""

import importlib

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou, masks_to_boxes

from detector import SCORE_MIN, detect, device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, shot_from_argv

eval_mod = importlib.import_module("3_evaluate")

OUT_PATH = WORK_DIR / "rpn_proposals.png"
TOP = 100  # 왼쪽 그림에 그릴 후보 수
YELLOW, PURPLE, GREEN = (0, 220, 255), (200, 0, 200), (0, 200, 0)


@torch.no_grad()
def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    shot = shot_from_argv()
    color, masks, labels = load_photo(shot)
    images, _ = model.transform([to_tensor(color, dev)])
    feats = model.backbone(images.tensors)
    proposals = model.rpn(images, feats)[0][0]  # 물체일 점수가 높은 순
    used = images.image_sizes[0]
    scale = torch.tensor([color.shape[1] / used[1], color.shape[0] / used[0]] * 2, device=dev)
    proposals = proposals * scale  # 모델에 넣은 크기 → 원래 사진 좌표

    per_place = model.rpn.anchor_generator.num_anchors_per_location()
    total = 0
    print(f"사진 {shot}: 모델에 넣은 크기 {used[0]}×{used[1]}")
    print("단계   특징 맵   앵커 수 (세로 × 가로 × 비율)")
    for (name, f), n in zip(feats.items(), per_place):
        h, w = f.shape[-2:]
        total += h * w * n
        print(f"{name:>4}   {h:>3}×{w:<4}  {h * w * n:>7,} = {h} × {w} × {n}")
    print(f"앵커 합계 {total:,}개 → RPN이 남긴 후보 {len(proposals):,}개", end="")

    found = detect(model, color, dev)
    print(f" → SCORE_MIN {SCORE_MIN} 이상 검출 {len(found[0])}개")
    gt_boxes = masks_to_boxes(torch.from_numpy(masks.astype(bool)).to(dev))
    overlap = box_iou(gt_boxes, proposals)
    print("정답 물체   클래스          IoU 0.5 이상 후보   가장 잘 겹친 IoU")
    for t, row in enumerate(overlap):
        name = classes.get(int(labels[t]), str(labels[t]))
        print(f"{t:>8}   {name:<14} {int((row >= 0.5).sum()):>8}개          {float(row.max()):.2f}")
    print(f"겹친 후보가 0개인 정답 물체: {int((overlap.max(dim=1).values < 0.5).sum())}개 (뒤 단계에서 찾을 수 없다)")

    left = color.copy()
    for x0, y0, x1, y1 in proposals[:TOP].round().int().tolist():
        cv2.rectangle(left, (x0, y0), (x1, y1), YELLOW, 1)
    cv2.putText(left, f"top {TOP} of {len(proposals)} proposals", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6)
    cv2.putText(left, f"top {TOP} of {len(proposals)} proposals", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, YELLOW, 2)
    right = color.copy()
    for m in masks:
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(right, contours, -1, GREEN, 3)
    for mask, label, score in zip(*found):
        eval_mod.outline(right, mask, PURPLE, f"{label} {score:.2f}")
    sheet = np.hstack([left, right])
    cv2.imwrite(str(OUT_PATH), cv2.resize(sheet, (1600, round(sheet.shape[0] * 1600 / sheet.shape[1]))))
    print(f"그림: {OUT_PATH.as_posix()}  (왼쪽 노랑 = 후보 상자, 오른쪽 보라 = 검출, 초록 = 정답)")


if __name__ == "__main__":
    main()
