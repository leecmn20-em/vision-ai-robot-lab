"""D4 실습 — model.pt가 사진 한 장을 볼 때 FPN 단계마다 만든 특징 맵을 그림으로 보고, 물체 안과 바깥의 반응을 비교한다. 다시 학습하지 않는다.

실행: python 2d_feature_maps.py   (code/D4 폴더에서. model.pt와 dataset이 있어야 한다. 검증용 첫 사진을 쓴다)
다른 사진: python 2d_feature_maps.py s014   (dataset 폴더의 사진 이름)
연습: 명령 끝에 sample. GPU가 없으면 CPU로 돈다(몇 초 더 걸린다)
화면: 모델에 넣은 크기, 단계마다 특징 맵 크기(세로×가로, 장수 256), 한 칸이 원래 사진의 몇 px인지, 그 단계가 맡는 앵커 크기,
      물체 안 평균 반응 ÷ 바깥 평균 반응
결과: feature_maps.png (왼쪽 위 = 사진과 정답 테두리(초록), 나머지 = 단계 0, 1, 2, 3, pool.
      256장을 칸마다 크기(L2 노름)로 합쳐 색으로 그렸다. 빨갈수록 반응이 크고 파랄수록 작다. 단계마다 따로 0~1로 맞췄다)
읽는 법: 앞 단계(0)는 칸이 작아 가장자리와 무늬에 반응하고, 뒤 단계로 갈수록 칸이 커져 물체 덩어리에 반응한다.
      물체 안 ÷ 바깥이 1보다 크면 그 단계가 물체 자리를 바닥과 구별하고 있다.
"""

import cv2
import numpy as np
import torch

from detector import device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, shot_from_argv

OUT_PATH = WORK_DIR / "feature_maps.png"
TILE_W = 480  # 그림 한 칸의 가로 px
GREEN = (0, 200, 0)


def to_original(fmap: torch.Tensor, used: tuple[int, int], padded: tuple[int, int], size: tuple[int, int]) -> np.ndarray:
    """특징 맵 256장(256×h×w) → 칸마다 L2 노름 → 모델이 채운 여백을 잘라 내고 원래 사진 크기(세로, 가로)로 늘린 지도."""
    norm = fmap.norm(dim=0).cpu().numpy()
    h, w = norm.shape
    vh, vw = max(round(h * used[0] / padded[0]), 1), max(round(w * used[1] / padded[1]), 1)
    return cv2.resize(norm[:vh, :vw], (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def tile(img: np.ndarray, text: str) -> np.ndarray:
    small = cv2.resize(img, (TILE_W, round(img.shape[0] * TILE_W / img.shape[1])))
    cv2.putText(small, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5)
    cv2.putText(small, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return small


@torch.no_grad()
def main() -> None:
    dev = device()
    model, _ = load_model(dev)
    shot = shot_from_argv()
    color, masks, _ = load_photo(shot)
    images, _ = model.transform([to_tensor(color, dev)])
    feats = model.backbone(images.tensors)
    used, padded = images.image_sizes[0], tuple(images.tensors.shape[-2:])
    inside = masks.any(axis=0)
    print(f"사진 {shot}: 원래 {color.shape[0]}×{color.shape[1]} → 모델에 넣은 크기 {used[0]}×{used[1]} (32의 배수로 여백을 채워 {padded[0]}×{padded[1]})")
    print("단계   특징 맵(세로×가로×장수)   한 칸 = 원래 사진   앵커 크기   물체 안 ÷ 바깥")
    photo = color.copy()
    for m in masks:
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(photo, contours, -1, GREEN, 3)
    tiles = [tile(photo, f"{shot}  answer = green")]
    for (name, f), (anchor,) in zip(feats.items(), model.rpn.anchor_generator.sizes):
        c, h, w = f.shape[1:]
        cell = color.shape[0] / used[0] * padded[0] / h
        heat = to_original(f[0], used, padded, color.shape[:2])
        ratio = heat[inside].mean() / heat[~inside].mean()
        print(f"{name:>4}   {h:>4}×{w:<4}×{c}            {cell:5.1f} px          {anchor:>3} px      {ratio:4.2f}배")
        scaled = np.uint8(255 * (heat - heat.min()) / max(heat.max() - heat.min(), 1e-9))
        mixed = cv2.addWeighted(cv2.applyColorMap(scaled, cv2.COLORMAP_JET), 0.7, color, 0.3, 0)
        tiles.append(tile(mixed, f"level {name}: {h}x{w}, in/out {ratio:.2f}"))
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(OUT_PATH), sheet)
    print(f"그림: {OUT_PATH.as_posix()}  (왼쪽 위 = 사진, 나머지 = 단계마다 반응. 빨갈수록 크다)")


if __name__ == "__main__":
    main()
