"""D4 실습 — 기준과 같은 조건으로 한 번 더 학습하면서, 바퀴가 끝날 때마다 학습용 사진과 검증용 사진의 손실을 같은 방법으로 잰다. model.pt는 건드리지 않는다.

실행: python 2c_val_loss.py   (code/D4 폴더에서. 1_export_dataset.py를 먼저 실행한다. 2_train_maskrcnn.py와 같은 학습을 한 번 더 하므로 그만큼 걸리고, 손실을 재는 시간이 더해진다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: 바퀴마다 학습용 사진 손실, 검증용 사진 손실, 둘의 차이
결과: val_log.csv (epoch, train_loss, val_loss), val_curve.png (굵은 검은 선 train = 학습용, 빨간 선 val = 검증용. 범례의 숫자는 마지막 바퀴 값)
읽는 법: 두 선이 같이 내려가면 검증용 사진에서도 답이 좋아지고 있다. 학습용 선은 내려가는데 검증용 선이 멈추거나 올라가면 학습용 사진을 외우는 중이다.
재는 방법: 바퀴가 끝난 뒤 모델 값을 고치지 않고(torch.no_grad) 사진을 BATCH장씩 넣어 손실을 내고 평균한다. 2_train_maskrcnn.py가 화면에 내는 손실은 값을 고쳐 가며 잰 바퀴 평균이라 이 값과 다르다.
검증용 손실도 검증용 사진의 정답을 써서 잰다. 정답을 모델 값을 고치는 데 쓰지 않을 뿐이다.
"""

import csv
import importlib
import sys

import cv2
import numpy as np
import torch

from detector import device
from photo_dataset import WORK_DIR, load_classes, load_photo, load_split

train_mod = importlib.import_module("2_train_maskrcnn")
plot_mod = importlib.import_module("2b_loss_plot")

LOG_PATH = WORK_DIR / "val_log.csv"
CURVE_PATH = WORK_DIR / "val_curve.png"
MEASURE_SEED = 0  # 손실을 잴 때마다 같은 난수로 잰다 (모델이 상자 후보를 고를 때 난수를 쓴다)


@torch.no_grad()
def mean_loss(model: torch.nn.Module, photos: list, dev: torch.device) -> float:
    """photos의 평균 손실. 모델 값은 고치지 않는다. 학습에 쓰는 난수 순서도 재기 전으로 되돌려 놓는다."""
    cpu_state = torch.random.get_rng_state()
    gpu_state = torch.cuda.get_rng_state_all() if dev.type == "cuda" else None
    torch.manual_seed(MEASURE_SEED)
    losses = []
    for i in range(0, len(photos), train_mod.BATCH):
        images, targets = train_mod.inputs(photos[i : i + train_mod.BATCH], dev)
        losses.append(sum(model(images, targets).values()).item())
    torch.random.set_rng_state(cpu_state)
    if gpu_state is not None:
        torch.cuda.set_rng_state_all(gpu_state)
    return float(np.mean(losses))


def main() -> None:
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 학습하지 않습니다. 그래도 CPU로 돌리려면 --cpu를 붙입니다.")
    classes, split = load_classes(), load_split()
    train_photos = [load_photo(s) for s in split["train"]]
    val_photos = [load_photo(s) for s in split["val"]]
    print(f"학습용 사진 {len(train_photos)}장으로 학습하고, 바퀴마다 학습용 {len(train_photos)}장과 검증용 {len(val_photos)}장의 손실을 잰다")
    rows = []

    def measure(epoch: int, model: torch.nn.Module, _: float) -> None:
        train_loss, val_loss = mean_loss(model, train_photos, dev), mean_loss(model, val_photos, dev)
        rows.append((epoch, round(train_loss, 4), round(val_loss, 4)))
        print(f"    학습용 {train_loss:.3f}  검증용 {val_loss:.3f}  차이 {val_loss - train_loss:+.3f}")
        with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss"])
            writer.writerows(rows)

    train_mod.train(train_photos, classes, dev, None, after_epoch=measure)
    cv2.imwrite(str(CURVE_PATH), plot_mod.draw([("train", [r[1] for r in rows]), ("val", [r[2] for r in rows])]))
    best = min(rows, key=lambda r: r[2])
    print(f"검증용 손실이 가장 낮은 바퀴: {best[0]}바퀴 {best[2]:.3f}  (마지막 바퀴 {rows[-1][2]:.3f})")
    print(f"저장: {LOG_PATH.as_posix()}, 그림 {CURVE_PATH.as_posix()} (굵은 검은 선 = 학습용, 빨간 선 = 검증용)")


if __name__ == "__main__":
    main()
