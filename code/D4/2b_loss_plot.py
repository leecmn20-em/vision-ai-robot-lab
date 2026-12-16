"""D4 실습 — 기준 학습과 실험의 train_log.csv를 한 그림(loss_curve.png)에 그린다.

실행: python 2b_loss_plot.py   (code/D4 폴더에서. train_log.csv가 있어야 한다. 실험을 한 뒤 다시 실행하면 실험 선이 더해진다)
연습: 명령 끝에 sample
화면: 이름마다 첫 바퀴 손실, 마지막 바퀴 손실, 기준과의 마지막 손실 차이
결과: loss_curve.png (가로 = 바퀴, 세로 = 손실. 굵은 검은 선 = 기준, 색 선 = exp 폴더의 실험)
그림의 글자는 영어다(OpenCV는 한글을 그리지 못한다). base = 기준, epoch = 바퀴, loss = 손실. 실험 이름도 영어로 지어야 그림에 나온다.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from photo_dataset import PRACTICE, WORK_DIR

OUT_PATH = WORK_DIR / "loss_curve.png"
WIDTH, HEIGHT = 900, 560  # 그림 크기 px
LEFT, RIGHT, TOP, BOTTOM = 70, 170, 30, 55  # 그래프 둘레 여백 px (오른쪽은 범례 자리)
Y_STEPS = 5  # 세로축 눈금 칸 수
BLACK, GRAY = (0, 0, 0), (200, 200, 200)
COLORS = [(0, 0, 220), (0, 140, 255), (0, 160, 0), (220, 80, 0), (180, 0, 180), (120, 120, 0), (90, 90, 90)]  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_losses(path: Path) -> list[float]:
    """train_log.csv의 loss 열."""
    with open(path, newline="", encoding="utf-8") as f:
        return [float(row["loss"]) for row in csv.DictReader(f)]


def read_curves() -> list[tuple[str, list[float]]]:
    """[(이름, 바퀴별 손실)]. 첫 줄이 기준이다."""
    base = WORK_DIR / "train_log.csv"
    if not base.exists():
        raise SystemExit(f"{base.as_posix()}가 없습니다. python 2_train_maskrcnn.py{' sample을' if PRACTICE else '를'} 먼저 실행하세요.")
    curves = [("base", read_losses(base))]
    curves += [(path.parent.name, read_losses(path)) for path in sorted((WORK_DIR / "exp").glob("*/train_log.csv"))]
    return [(name, losses) for name, losses in curves if losses]


def draw(curves: list[tuple[str, list[float]]]) -> np.ndarray:
    """손실 곡선 그림. 기준을 굵은 검은 선으로 먼저 그리고 실험을 그 위에 얇게 그린다(겹쳐도 둘 다 보이게)."""
    img = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    epochs = max(len(losses) for _, losses in curves)
    top = max(max(losses) for _, losses in curves)

    def at(epoch: int, loss: float) -> tuple[int, int]:
        x = LEFT + (epoch - 1) / max(epochs - 1, 1) * (WIDTH - LEFT - RIGHT)
        y = HEIGHT - BOTTOM - loss / top * (HEIGHT - TOP - BOTTOM)
        return round(x), round(y)

    for k in range(Y_STEPS + 1):
        loss = top * k / Y_STEPS
        y = at(1, loss)[1]
        cv2.line(img, (LEFT, y), (WIDTH - RIGHT, y), GRAY, 1)
        cv2.putText(img, f"{loss:.1f}", (LEFT - 50, y + 5), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    for epoch in range(1, epochs + 1):
        x = at(epoch, 0)[0]
        cv2.line(img, (x, HEIGHT - BOTTOM), (x, HEIGHT - BOTTOM + 5), BLACK, 1)
        cv2.putText(img, str(epoch), (x - 5, HEIGHT - BOTTOM + 22), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    cv2.rectangle(img, (LEFT, TOP), (WIDTH - RIGHT, HEIGHT - BOTTOM), BLACK, 1)
    cv2.putText(img, "epoch", ((LEFT + WIDTH - RIGHT) // 2 - 25, HEIGHT - 12), FONT, 0.6, BLACK, 1, cv2.LINE_AA)
    cv2.putText(img, "loss", (LEFT + 8, TOP + 20), FONT, 0.6, BLACK, 1, cv2.LINE_AA)

    for i, (name, losses) in enumerate(curves):
        color = BLACK if i == 0 else COLORS[(i - 1) % len(COLORS)]
        points = np.array([at(epoch, loss) for epoch, loss in enumerate(losses, 1)], np.int32)
        cv2.polylines(img, [points], False, color, 4 if i == 0 else 2, cv2.LINE_AA)
        y = TOP + 20 + i * 26
        cv2.line(img, (WIDTH - RIGHT + 12, y - 5), (WIDTH - RIGHT + 42, y - 5), color, 4 if i == 0 else 2)
        cv2.putText(img, f"{name} {losses[-1]:.4f}", (WIDTH - RIGHT + 50, y), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    return img


def main() -> None:
    curves = read_curves()
    base_last = curves[0][1][-1]
    print("이름\t바퀴\t첫 손실\t마지막 손실\t기준과 차이")
    for i, (name, losses) in enumerate(curves):
        diff = "" if i == 0 else f"{losses[-1] - base_last:+.4f}"
        print(f"{'기준' if i == 0 else name}\t{len(losses)}\t{losses[0]:.4f}\t{losses[-1]:.4f}\t{diff}")
    cv2.imwrite(str(OUT_PATH), draw(curves))
    print(f"그림: {OUT_PATH.as_posix()} (범례의 숫자는 마지막 바퀴 손실)")
    if len(curves) == 1:
        print("exp 폴더에 실험이 아직 없어 기준 선만 그렸습니다. 실험을 한 뒤 다시 실행하면 선이 더해집니다.")


if __name__ == "__main__":
    main()
