"""D4 실습 — 모델의 첫 합성곱 층(ResNet-50 conv1: 7×7 필터 64개)을 그림으로 보고, 그중 4개를 우리 사진에 직접 합성곱해 본다. 다시 학습하지 않는다.

실행: python 2f_first_filters.py   (code/D4 폴더에서. 검증용 첫 사진을 쓴다). 다른 사진: python 2f_first_filters.py s014
연습: 명령 끝에 sample
화면: 첫 층 필터 모양(필터 수 × 색 3 × 7 × 7), 이 층이 학습에서 고정이라 COCO 값 그대로라는 것, 고른 필터 4개의 번호와 반응 범위
결과: first_filters.png (왼쪽: 필터 64개를 8×8로. 필터마다 따로 0~255로 맞춰 색으로 그렸다.
      오른쪽: 사진과, 반응이 가장 넓게 퍼진 필터 4개를 사진에 합성곱한 결과. 밝을수록 반응이 크다)
읽는 법: 필터에는 한쪽 밝고 반대쪽 어두운 줄무늬(가장자리 찾기)와 색 덩어리(색 찾기)가 많다.
      설명 3의 「합성곱」에서 손으로 계산한 3×3 필터와 같은 계산을 7×7, 색 3장으로 한다.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detector import device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, shot_from_argv

OUT_PATH = WORK_DIR / "first_filters.png"
CELL = 48  # 필터 하나를 그릴 크기(px)
SHOW = 4  # 사진에 적용해 볼 필터 수


def filter_sheet(w: torch.Tensor) -> np.ndarray:
    """필터 64개(64×3×7×7, RGB) → 8×8 격자 그림(BGR)."""
    cells = []
    for k, f in enumerate(w.cpu().numpy()):
        f = (f - f.min()) / max(f.max() - f.min(), 1e-9)
        img = cv2.resize(np.uint8(255 * f.transpose(1, 2, 0)[:, :, ::-1]), (CELL, CELL), interpolation=cv2.INTER_NEAREST)
        cv2.putText(img, str(k), (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cells.append(cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    return np.vstack([np.hstack(cells[r * 8:(r + 1) * 8]) for r in range(len(cells) // 8)])


@torch.no_grad()
def main() -> None:
    dev = device()
    model, _ = load_model(dev)
    conv1 = model.backbone.body.conv1
    w = conv1.weight
    print(f"첫 합성곱 층 필터: {tuple(w.shape)} = 필터 {w.shape[0]}개 × 색 {w.shape[1]}장 × {w.shape[2]}×{w.shape[3]}, "
          f"보폭 {conv1.stride[0]}, 모델 값 {w.numel():,}개")
    print("이 층은 학습에서 고정했다(설명 3 「앞쪽 층은 고정」). 그래서 이 그림은 COCO에서 배운 값 그대로다.")

    shot = shot_from_argv()
    color = load_photo(shot)[0]
    images, _ = model.transform([to_tensor(color, dev)])  # 모델과 같게 크기와 밝기 기준을 맞춘다
    x = images.tensors[:, :, : images.image_sizes[0][0], : images.image_sizes[0][1]]
    out = F.conv2d(x, w, stride=1, padding=3)[0]  # 보폭 1로 해서 사진 크기를 유지한다(모델은 보폭 2)
    spread = out.flatten(1).std(dim=1)
    picks = spread.argsort(descending=True)[:SHOW].tolist()
    print(f"사진 {shot}에서 반응이 가장 넓게 퍼진 필터 {SHOW}개:")
    tiles = [cv2.resize(color, (320, round(color.shape[0] * 320 / color.shape[1])))]
    for k in picks:
        r = out[k].cpu().numpy()
        print(f"  필터 {k:>2}: 반응 {r.min():7.2f} ~ {r.max():6.2f}, 표준편차 {spread[k]:.2f}")
        img = np.uint8(255 * (r - r.min()) / max(r.max() - r.min(), 1e-9))
        img = cv2.cvtColor(cv2.resize(img, tiles[0].shape[1::-1]), cv2.COLOR_GRAY2BGR)
        cv2.putText(img, f"filter {k}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(img)
    right = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4]), np.hstack([tiles[4], np.full_like(tiles[4], 255)])])
    left = filter_sheet(w)
    pad = max(right.shape[0] - left.shape[0], 0)
    left = cv2.copyMakeBorder(left, 0, pad, 0, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    right = cv2.copyMakeBorder(right, 0, max(left.shape[0] - right.shape[0], 0), 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(OUT_PATH), np.hstack([left, right]))
    print(f"그림: {OUT_PATH.as_posix()}  (왼쪽 = 필터 64개, 오른쪽 = 사진과 필터 {SHOW}개의 반응)")


if __name__ == "__main__":
    main()
