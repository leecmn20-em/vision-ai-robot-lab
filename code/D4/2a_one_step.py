"""D4 실습 — 학습을 시작하기 전에 학습용 사진 BATCH장으로 세 스텝만 돌려 본다. model.pt는 만들지 않는다.

실행: python 2a_one_step.py   (code/D4 폴더에서. 1_export_dataset.py를 먼저 실행한다. 처음이면 사전학습 가중치 약 170 MB를 받는다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: 1) 모델 값(파라미터) 개수: 전체, 값이 고정된 것, 학습으로 바뀌는 것, 그중 새로 붙인 층
      2) 스텝마다 손실 다섯 가지와 합. 같은 사진으로 세 번 고치므로 합이 줄어든다
      3) 한 스텝에 걸린 시간, 그것으로 계산한 학습 시간, GPU 메모리 사용량
결과: one_step.txt (화면에 나온 내용 그대로)
손실 다섯 가지 (모델 답이 정답과 다른 정도. 2_train_maskrcnn.py는 이 다섯을 더한 값을 줄인다):
  후보: 물체인가   상자 후보마다 물체가 있다고 한 답이 틀린 정도 (loss_objectness)
  후보: 상자 위치  상자 후보의 위치가 정답 상자와 다른 정도 (loss_rpn_box_reg)
  클래스 번호      후보마다 낸 클래스 번호가 틀린 정도 (loss_classifier)
  상자 위치        마지막으로 낸 상자가 정답 상자와 다른 정도 (loss_box_reg)
  마스크           상자 안에서 낸 마스크가 정답 마스크와 다른 정도 (loss_mask)
"""

import importlib
import sys
import time

import torch

from detector import build_model, device
from photo_dataset import WORK_DIR, load_classes, load_photo, load_split

train_mod = importlib.import_module("2_train_maskrcnn")

STEPS = 3  # 같은 사진으로 값을 고치는 횟수
OUT_PATH = WORK_DIR / "one_step.txt"
NAMES = {  # 모델이 내는 손실 이름 -> 화면에 쓰는 이름
    "loss_objectness": "후보: 물체인가",
    "loss_rpn_box_reg": "후보: 상자 위치",
    "loss_classifier": "클래스 번호",
    "loss_box_reg": "상자 위치",
    "loss_mask": "마스크",
}


def count_lines(model: torch.nn.Module) -> list[str]:
    """모델 값 개수: 전체, 고정, 학습, 새로 붙인 층."""
    total = sum(p.numel() for p in model.parameters())
    learned = sum(p.numel() for p in model.parameters() if p.requires_grad)
    heads = model.roi_heads
    new = sum(p.numel() for part in (heads.box_predictor, heads.mask_predictor) for p in part.parameters())
    return [
        f"모델 값 {total:,}개",
        f"  값이 고정된 것 {total - learned:,}개 ({(total - learned) / total:.1%})  COCO에서 배운 값 그대로 둔다",
        f"  학습으로 바뀌는 것 {learned:,}개 ({learned / total:.1%})",
        f"    그중 새로 붙인 층 {new:,}개 ({new / total:.1%})  클래스 수에 따라 크기가 달라진다",
    ]


def wait_gpu(dev: torch.device) -> None:
    """GPU 계산이 끝날 때까지 기다린다. 안 기다리면 시간이 실제보다 짧게 재진다."""
    if dev.type == "cuda":
        torch.cuda.synchronize()


def run_steps(model: torch.nn.Module, batch: list, dev: torch.device) -> tuple[list[str], float]:
    """같은 사진 묶음으로 STEPS번 값을 고친다. (스텝마다 손실 한 줄, 첫 스텝을 뺀 한 스텝 평균 초). 첫 스텝은 준비 시간이 들어 있어 뺀다."""
    optimizer = train_mod.make_optimizer(model)
    images, targets = train_mod.inputs(batch, dev)
    lines, seconds = ["스텝\t" + "\t".join(NAMES.values()) + "\t합"], []
    for step in range(1, STEPS + 1):
        wait_gpu(dev)
        start = time.time()
        losses = model(images, targets)
        loss = sum(losses.values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        wait_gpu(dev)
        seconds.append(time.time() - start)
        lines.append(f"{step}\t" + "\t".join(f"{losses[k].item():.3f}" for k in NAMES) + f"\t{loss.item():.3f}")
    return lines, sum(seconds[1:]) / len(seconds[1:])


def time_lines(per_step: float, n_train: int, dev: torch.device) -> list[str]:
    """한 스텝 시간으로 계산한 학습 시간과 GPU 메모리."""
    steps = -(-n_train // train_mod.BATCH) * train_mod.EPOCHS
    lines = [
        f"한 스텝 {per_step:.2f}초 (사진 {train_mod.BATCH}장, 첫 스텝 제외 평균)",
        f"학습용 사진 {n_train}장 ÷ BATCH {train_mod.BATCH} = 바퀴당 {-(-n_train // train_mod.BATCH)}스텝, {train_mod.EPOCHS}바퀴 = {steps}스텝",
        f"계산한 학습 시간 {steps} × {per_step:.2f}초 = {steps * per_step / 60:.1f}분",
    ]
    if dev.type == "cuda":
        used = torch.cuda.max_memory_allocated() / 1e9
        whole = torch.cuda.get_device_properties(dev).total_memory / 1e9
        lines.append(f"GPU 메모리: 가장 많이 쓴 때 {used:.1f} GB / 전체 {whole:.1f} GB ({used / whole:.0%})")
    return lines


def main() -> None:
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 돌리지 않습니다. CPU로 돌리려면 --cpu를 붙입니다.")
    classes, shots = load_classes(), load_split()["train"]
    batch = [load_photo(s) for s in shots[: train_mod.BATCH]]
    torch.manual_seed(train_mod.SEED)
    model = build_model(max(classes) + 1, pretrained=True).to(dev).train()
    lines = count_lines(model)
    steps, per_step = run_steps(model, batch, dev)
    lines += ["", f"사진 {', '.join(shots[: train_mod.BATCH])}으로 {STEPS}스텝 (손실은 값을 고치기 전에 잰 것)"] + steps
    lines += [""] + time_lines(per_step, len(shots), dev)
    text = "\n".join(lines)
    print(text)
    OUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"저장: {OUT_PATH.as_posix()}  (model.pt는 만들지 않았습니다. 학습은 python 2_train_maskrcnn.py)")


if __name__ == "__main__":
    main()
