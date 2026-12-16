"""D4 실습 — dataset 폴더의 학습용 사진으로 Mask R-CNN을 전이학습하고 model.pt로 저장한다.

실행: python 2_train_maskrcnn.py   (1_export_dataset.py를 먼저 실행한다)
      GPU를 못 쓰면 학습하지 않고 멈춘다. 그래도 CPU로 돌리려면(매우 느리다) python 2_train_maskrcnn.py --cpu
연습: python 2_train_maskrcnn.py sample   (sample/dataset으로 학습해 sample/model.pt와 sample/train_log.csv에 저장한다. 실제 model.pt와 train_log.csv는 건드리지 않는다. GPU가 없으면 python 2_train_maskrcnn.py sample --cpu)
화면: 한 바퀴(epoch)마다 평균 손실과 걸린 시간, 끝나면 model.pt 파일 크기와 학습 시간. 손실이 바퀴마다 대체로 줄어들면 학습이 되고 있는 것이다.
결과: model.pt, train_log.csv (바퀴 번호, 평균 손실, 걸린 초. 바퀴마다 다시 쓴다). 연습이면 sample 폴더 안에 쓴다
아래 값은 고치지 않고 그대로 쓴다. 다만 GPU 메모리가 모자라 CUDA out of memory가 나면 강사에게 알린 뒤, 강사가 허락할 때만 BATCH를 바꾼다.
"""

import csv
import sys
import time

import numpy as np
import torch

from detector import MODEL_PATH, build_model, device, save_model, to_tensor
from photo_dataset import (
    PRACTICE,
    WORK_DIR,
    load_classes,
    load_photo,
    load_split,
    mask_box,
)

EPOCHS = 10  # 학습용 사진 전체를 몇 바퀴 보나
BATCH = 2  # 한 번에 보는 사진 수
LR = 0.005  # 학습률
SEED = 0
LOG_PATH = WORK_DIR / "train_log.csv"  # 연습(sample)이면 sample/train_log.csv


def target(masks: np.ndarray, labels: np.ndarray, dev: torch.device) -> dict[str, torch.Tensor]:
    """정답 한 장: 물체마다 상자·클래스 번호·마스크."""
    return {
        "boxes": torch.tensor([mask_box(m) for m in masks], dtype=torch.float32, device=dev),
        "labels": torch.from_numpy(labels).to(dev),
        "masks": torch.from_numpy(masks).to(dev),
    }


def write_log(rows: list[tuple[int, float, float]], path=LOG_PATH) -> None:
    """바퀴마다 (바퀴 번호, 평균 손실, 걸린 초)를 train_log.csv에 다시 쓴다."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "seconds"])
        writer.writerows(rows)


def inputs(batch: list, dev: torch.device) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """사진 묶음(컬러, 마스크들, 클래스 번호들)을 모델에 넣는 모양(사진 목록, 정답 목록)으로 바꾼다."""
    return [to_tensor(color, dev) for color, _, _ in batch], [target(masks, labels, dev) for _, masks, labels in batch]


def make_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    """손실이 줄어드는 쪽으로 모델 값을 고치는 도구. 값이 고정된 층은 빼고 넘긴다."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(params, lr=LR, momentum=0.9, weight_decay=0.0005)


def train(photos: list, classes: dict[int, str], dev: torch.device, log_path=LOG_PATH, seed: int = SEED, after_epoch=None) -> torch.nn.Module:
    """COCO 사전학습 모델에서 시작해 photos(컬러, 마스크들, 클래스 번호들)로 EPOCHS바퀴 학습한다. 4_experiment.py도 이 함수를 쓴다. seed는 새로 붙인 층의 처음 값과 사진 순서를 정한다. log_path가 None이면 train_log.csv를 쓰지 않는다. after_epoch(바퀴 번호, 모델, 그 바퀴 평균 손실)을 주면 바퀴가 끝날 때마다 부른다(둘 다 2c_val_loss.py가 쓴다)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(max(classes) + 1, pretrained=True).to(dev).train()
    optimizer = make_optimizer(model)

    log = []
    for epoch in range(1, EPOCHS + 1):
        start, losses = time.time(), []
        order = rng.permutation(len(photos))
        for i in range(0, len(order), BATCH):
            images, targets = inputs([photos[j] for j in order[i : i + BATCH]], dev)
            loss = sum(model(images, targets).values())  # 상자·클래스·마스크 손실의 합
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        mean_loss, seconds = float(np.mean(losses)), time.time() - start
        print(f"{epoch}/{EPOCHS}바퀴  손실 {mean_loss:.3f}  {seconds:.0f}초")
        log.append((epoch, round(mean_loss, 4), round(seconds, 1)))
        if log_path:
            write_log(log, log_path)
        if after_epoch:
            after_epoch(epoch, model, mean_loss)
    return model


def main() -> None:
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 학습하지 않습니다. 위 안내대로 torch를 다시 설치하세요. "
                         f"그래도 CPU로 돌리려면: python 2_train_maskrcnn.py{' sample' if PRACTICE else ''} --cpu")
    classes = load_classes()
    shots = load_split()["train"]
    photos = [load_photo(s) for s in shots]  # 사진이 수십 장이라 메모리에 모두 올린다
    print(f"학습용 사진 {len(photos)}장, 클래스 {classes}")
    start = time.time()
    model = train(photos, classes, dev)
    save_model(model, classes)
    print(f"저장: {MODEL_PATH.as_posix()} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB), 학습 {(time.time() - start) / 60:.1f}분")


if __name__ == "__main__":
    main()
