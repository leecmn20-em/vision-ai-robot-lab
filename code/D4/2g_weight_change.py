"""D4 실습 — model.pt의 모델 값이 COCO에서 받은 처음 값에서 얼마나 바뀌었는지 부분마다 잰다. 다시 학습하지 않는다.

실행: python 2g_weight_change.py   (code/D4 폴더에서. COCO 가중치는 실습 3 학습 때 받아 둔 것을 쓴다)
연습: 명령 끝에 sample
화면과 결과 weight_change.txt: 부분마다 모델 값 수, 바뀐 정도(바뀐 양의 크기 ÷ 처음 값의 크기, %).
      크기는 값을 모두 제곱해 더한 뒤 제곱근(L2 노름)이다.
읽는 법: conv1과 layer1은 0%다(학습에서 고정). 새로 붙인 층(상자·클래스 마지막 층, 마스크 마지막 층)은 COCO 값이 없어 「새로 붙임」이다.
      나머지는 몇 %만 바뀐다 = 전이학습은 COCO에서 배운 값을 조금 고쳐 쓴 것이다.
"""

import torch
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)

from detector import MODEL_PATH, device, load_model
from photo_dataset import WORK_DIR

OUT_PATH = WORK_DIR / "weight_change.txt"
PARTS = [  # (이름 앞부분, 화면에 쓸 이름)
    ("backbone.body.conv1.", "백본 conv1 (첫 합성곱)"),
    ("backbone.body.layer1.", "백본 layer1"),
    ("backbone.body.layer2.", "백본 layer2"),
    ("backbone.body.layer3.", "백본 layer3"),
    ("backbone.body.layer4.", "백본 layer4"),
    ("backbone.fpn.", "FPN (특징 맵 단계)"),
    ("rpn.", "RPN (후보 상자)"),
    ("roi_heads.box_head.", "상자 단계 (7×7 → 1024)"),
    ("roi_heads.box_predictor.", "상자·클래스 마지막 층"),
    ("roi_heads.mask_head.", "마스크 단계 (14×14)"),
    ("roi_heads.mask_predictor.", "마스크 마지막 층 (28×28)"),
]
NEW = ("roi_heads.box_predictor.", "roi_heads.mask_predictor.")  # detector.build_model이 새로 붙인 층


def main() -> None:
    dev = device()
    model, _ = load_model(dev)
    learned = model.state_dict()
    coco = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT, weights_backbone=None).state_dict()
    lines = [f"{MODEL_PATH.as_posix()}와 COCO 처음 값 비교", "   모델 값 수   바뀐 정도   부분"]
    for prefix, label in PARTS:
        keys = [k for k, v in learned.items() if k.startswith(prefix) and v.is_floating_point() and "running_" not in k]
        count = sum(learned[k].numel() for k in keys)
        if prefix in NEW:
            lines.append(f"{count:>12,}   새로 붙임   {label}")
            continue
        diff = sum(float((learned[k].cpu() - coco[k]).pow(2).sum()) for k in keys) ** 0.5
        base = sum(float(coco[k].pow(2).sum()) for k in keys) ** 0.5
        lines.append(f"{count:>12,}   {100 * diff / base:7.2f}%   {label}")
    text = "\n".join(lines)
    print(text)
    OUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
