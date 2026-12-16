"""D4 실습 — 사진의 일부를 회색 네모로 가려 가며 검출 하나의 점수가 얼마나 떨어지는지 지도로 그린다. 모델이 물체의 어느 부분을 보고 답하는지 본다. 다시 학습하지 않는다.

실행: python 3g_occlusion.py   (code/D4 폴더에서. 검증용 첫 사진에서 SCORE_MIN 이상 검출 중 점수가 가장 낮은 것 = 모델이 가장 덜 확신한 검출을 쓴다)
다른 사진: python 3g_occlusion.py s014
연습: 명령 끝에 sample. GPU로 약 10~30초, CPU면 몇 분 걸린다
재는 방법: 고른 검출의 상자 둘레를 가로세로 GRID칸으로 나누고, 칸마다 그 칸을 가운데에 둔 회색 네모(상자의 절반 크기)로 가린 사진을 모델에 넣는다.
      원래 검출과 마스크가 가장 많이 겹치는(IoU 0.3 이상) 같은 클래스 검출의 점수를 그 칸의 점수로 쓴다(그런 검출이 없으면 0).
화면: 고른 검출, 가린 자리 수, 점수가 가장 많이 떨어진 자리 3곳과 그때 점수
결과: occlusion.png (왼쪽: 사진과 고른 검출(보라). 오른쪽: 칸마다 점수 하락. 가장 많이 떨어진 칸이 빨강. 가장 큰 하락이 0.1보다 작으면 0.1을 빨강으로 맞춰 거의 파랗게 나온다) = 빨간 곳을 보고 모델이 답한다
"""

import cv2
import numpy as np
import torch

from detector import SCORE_MIN, device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, shot_from_argv

OUT_PATH = WORK_DIR / "occlusion.png"
GRID = 8  # 가로세로 칸 수
PURPLE = (200, 0, 200)


def matched_score(model, img: np.ndarray, dev, label: int, mask: np.ndarray) -> float:
    out = model([to_tensor(img, dev)])[0]
    best, score = 0.0, 0.0
    for m, lab, s in zip(out["masks"][:, 0] > 0.5, out["labels"], out["scores"]):
        if int(lab) != label:
            continue
        m = m.cpu().numpy()
        v = (m & mask).sum() / max((m | mask).sum(), 1)
        if v > best:
            best, score = v, float(s)
    return score if best >= 0.3 else 0.0


@torch.no_grad()
def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    shot = shot_from_argv()
    color = load_photo(shot)[0]
    out = model([to_tensor(color, dev)])[0]
    n = int((out["scores"] >= SCORE_MIN).sum())  # 점수 높은 순이라 n - 1번이 SCORE_MIN 이상 중 가장 낮다
    if n == 0:
        raise SystemExit(f"{shot}에서 SCORE_MIN {SCORE_MIN} 이상 검출이 없습니다. 다른 사진 이름을 주세요.")
    label, base = int(out["labels"][n - 1]), float(out["scores"][n - 1])
    mask = (out["masks"][n - 1, 0] > 0.5).cpu().numpy()
    x0, y0, x1, y1 = out["boxes"][n - 1].tolist()
    bw, bh = x1 - x0, y1 - y0
    h, w = color.shape[:2]
    left, top = max(int(x0 - bw / 2), 0), max(int(y0 - bh / 2), 0)  # 상자 둘레로 상자 크기의 절반씩 더 본다
    right, bottom = min(int(x1 + bw / 2), w), min(int(y1 + bh / 2), h)
    cw, ch = (right - left) / GRID, (bottom - top) / GRID
    print(f"사진 {shot}: 고른 검출 = {classes.get(label, label)} 점수 {base:.2f}, 상자 {bw:.0f}×{bh:.0f} px")
    print(f"가림 네모 {bw / 2:.0f}×{bh / 2:.0f} px (상자의 절반), {GRID}×{GRID} = {GRID * GRID}자리를 하나씩 가린다")
    drop = np.zeros((GRID, GRID), np.float32)
    gray = np.full_like(color, 128)
    for r in range(GRID):
        for c in range(GRID):
            cy, cx = top + (r + 0.5) * ch, left + (c + 0.5) * cw
            ya, yb = max(round(cy - bh / 4), 0), round(cy + bh / 4)
            xa, xb = max(round(cx - bw / 4), 0), round(cx + bw / 4)
            img = color.copy()
            img[ya:yb, xa:xb] = gray[ya:yb, xa:xb]
            drop[r, c] = base - matched_score(model, img, dev, label, mask)
    print("점수가 가장 많이 떨어진 자리 (행, 열은 0부터, 왼쪽 위가 0, 0):")
    for k in np.argsort(drop, axis=None)[::-1][:3]:
        r, c = divmod(int(k), GRID)
        print(f"  행 {r}, 열 {c}: {base:.3f} → {base - drop[r, c]:.3f}")
    print(f"가려도 점수가 0.05 넘게 안 떨어진 자리: {int((drop <= 0.05).sum())} / {GRID * GRID}")

    crop = color[top:bottom, left:right].copy()
    contours, _ = cv2.findContours(mask[top:bottom, left:right].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, contours, -1, PURPLE, 2)
    heat = cv2.resize(np.uint8(255 * np.clip(drop / max(float(drop.max()), 0.1), 0, 1)), crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    mixed = cv2.addWeighted(cv2.applyColorMap(heat, cv2.COLORMAP_JET), 0.6, crop, 0.4, 0)
    cv2.drawContours(mixed, contours, -1, (255, 255, 255), 2)
    sheet = np.hstack([crop, np.full((crop.shape[0], 12, 3), 255, np.uint8), mixed])
    cv2.imwrite(str(OUT_PATH), cv2.resize(sheet, (1000, round(sheet.shape[0] * 1000 / sheet.shape[1]))))
    print(f"그림: {OUT_PATH.as_posix()}  (오른쪽 빨간 칸 = 가렸을 때 점수가 많이 떨어진 곳)")


if __name__ == "__main__":
    main()
