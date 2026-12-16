"""D4 실습 — model.pt를 한 번만 돌리고, 같은 물체로 보는 기준 IOU_MIN을 0.5에서 0.95까지 올려 가며 네 수를 다시 센다.

실행: python 3e_iou_sweep.py   (code/D4 폴더에서. model.pt, dataset이 있고 3_evaluate.py의 iou() 빈칸을 채운 뒤. 다시 학습하지 않는다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: IOU_MIN마다 정검출·오분류·미검출·오검출·정밀도·재현율, IoU가 가장 낮은 물체 5개
결과: iou_sweep.csv
읽는 법: IOU_MIN 0.5 줄은 results/summary.txt와 같다. IOU_MIN을 올리면 마스크가 덜 겹친 검출이 짝을 잃어, 정검출 1개가 오검출 1개와 미검출 1개로 바뀐다.
        모델은 그대로다. 채점 기준만 엄격해진다. 어느 IOU_MIN에서 정검출이 줄기 시작하는지가 이 모델 마스크의 정확도다.
3_evaluate.py의 IOU_MIN은 고치지 않는다. 이 파일이 실행하는 동안에만 값을 바꿔 짝짓는다.
"""

import csv
import importlib
import sys

from detector import detect, device, load_model
from photo_dataset import WORK_DIR, load_photo, load_split

eval_mod = importlib.import_module("3_evaluate")

LEVELS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
OUT_PATH = WORK_DIR / "iou_sweep.csv"
LOWEST = 5  # IoU가 낮은 물체를 몇 개 보여 주나


def count(pred_masks, pred_labels, true_masks, true_labels, level: float) -> tuple[dict, dict]:
    """IOU_MIN = level로 짝지었을 때 이 사진의 네 수와 짝 {검출 번호: (정답 번호, IoU)}."""
    eval_mod.IOU_MIN = level
    pairs = eval_mod.match(pred_masks, true_masks)
    correct = sum(1 for p, (t, _) in pairs.items() if pred_labels[p] == true_labels[t])
    return {"correct": correct, "confused": len(pairs) - correct, "missed": len(true_labels) - len(pairs), "false": len(pred_labels) - len(pairs)}, pairs


def ratio(num: int, den: int) -> str:
    return f"{num / den:.2f}" if den else "—"


def main() -> None:
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 돌리지 않습니다. CPU로 돌리려면 --cpu를 붙입니다.")
    model, classes = load_model(dev)
    totals = {level: {"correct": 0, "confused": 0, "missed": 0, "false": 0} for level in LEVELS}
    matched = []  # IOU_MIN 0.5에서 짝지은 물체: (IoU, 사진, 정답 클래스 번호)
    for shot in load_split()["val"]:
        color, true_masks, true_labels = load_photo(shot)
        masks, labels, _ = detect(model, color, dev)
        for level in LEVELS:
            counts, pairs = count(masks, labels, true_masks.astype(bool), true_labels, level)
            for key, value in counts.items():
                totals[level][key] += value
            if level == LEVELS[0]:
                matched += [(v, shot, int(true_labels[t])) for t, v in pairs.values()]
    truth = sum(totals[LEVELS[0]][k] for k in ("correct", "confused", "missed"))
    print("IOU_MIN  정검출 오분류 미검출 오검출  정밀도 재현율")
    table = []
    for level in LEVELS:
        c = totals[level]
        row = {"iou_min": level, **c, "precision": ratio(c["correct"], c["correct"] + c["confused"] + c["false"]), "recall": ratio(c["correct"], truth)}
        table.append(row)
        print(f"{level:>7}  {c['correct']:>5} {c['confused']:>5} {c['missed']:>5} {c['false']:>5}  {row['precision']:>6} {row['recall']:>6}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f"IoU가 가장 낮은 물체 {min(LOWEST, len(matched))}개 (IOU_MIN {LEVELS[0]}에서 짝지은 {len(matched)}개 중):")
    for v, shot, label in sorted(matched)[:LOWEST]:
        print(f"  {shot} {label} {classes[label]}  IoU {v:.3f}")
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
