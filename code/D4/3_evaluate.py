"""D4 실습 — 학습에 쓰지 않은 검증용 사진(val)으로 model.pt를 확인한다.

실행: python 3_evaluate.py   (2_train_maskrcnn.py를 먼저 실행한다)
연습: python 3_evaluate.py sample   (python 2_train_maskrcnn.py sample이 만든 sample/model.pt와 sample/dataset을 읽고, 결과도 sample/results에 쓴다. 실제 model.pt와 results는 건드리지 않는다)
결과: 화면과 results/summary.txt에 정검출·오분류·미검출·오검출 수와 표,
      results/s004.png ...에 사진마다 결과 그림, results/cases.csv에 검출 하나마다 한 줄(3b_per_class.py가 읽는다)
그림의 선 색: 초록 = 정검출, 주황 = 오분류, 빨강 = 오검출(모델만 찾음), 파랑 = 미검출(정답에만 있음)
선 옆 글자: 모델이 낸 클래스 번호와 점수. 놓친 물체는 정답 클래스 번호.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from detector import detect, device, load_model
from photo_dataset import WORK_DIR, load_photo, load_split

IOU_MIN = 0.5  # 모델 마스크가 정답 마스크와 IoU(겹친 정도, 0~1)가 이 값 이상이어야 같은 물체로 본다
OUT_DIR = WORK_DIR / "results"  # 연습(sample)이면 sample/results
GREEN, ORANGE, RED, BLUE = (0, 160, 0), (0, 120, 255), (0, 0, 220), (220, 80, 0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """두 마스크가 겹친 정도. 1 = 똑같음, 0 = 안 겹침."""
    inter = np.logical_and(a, b).sum()  # 둘 다 1인 픽셀 수 = 겹친 넓이
    union = np.logical_or(a, b).sum()  # 둘 중 하나라도 1인 픽셀 수 = 합친 넓이
    if union == 0:
        return 0.0
    # TODO(빈칸): 겹친 넓이 inter와 합친 넓이 union으로 IoU(0~1)를 낸다.
    return float(inter/union)


def match(pred_masks: np.ndarray, true_masks: np.ndarray) -> dict[int, tuple[int, float]]:
    """점수 높은 검출부터, 아직 짝이 없는 정답 중 가장 많이 겹치는 것과 짝짓는다. {검출 번호: (정답 번호, IoU)}."""
    pairs, used = {}, set()
    for p, pm in enumerate(pred_masks):
        best, best_iou = -1, IOU_MIN
        for t, tm in enumerate(true_masks):
            if t not in used and (v := iou(pm, tm)) >= best_iou:
                best, best_iou = t, v
        if best >= 0:
            pairs[p] = (best, best_iou)
            used.add(best)
    return pairs


def outline(img: np.ndarray, mask: np.ndarray, color: tuple, text: str) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (0, 0, 0), 7)  # 검은 바탕선: 물체 색과 선 색이 비슷해도 보이게
    cv2.drawContours(img, contours, -1, color, 3)
    x, y, _, _ = cv2.boundingRect(np.vstack(contours))
    org = (x, max(y - 8, 24))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)


def judge_photo(model, dev, shot: str, load=load_photo):
    """검증용 사진 한 장을 모델로 돌려 검출마다 (종류, 정답 클래스, 모델 클래스, 점수, IoU) 한 줄을 만들고, 결과 그림을 그린다."""
    color, true_masks, true_labels = load(shot)
    masks, labels, scores = detect(model, color, dev)
    pairs = match(masks, true_masks.astype(bool))
    img, rows = color.copy(), []
    for p, (mask, label, score) in enumerate(zip(masks, labels, scores)):
        if p in pairs:
            t, v = pairs[p]
            same = label == true_labels[t]
            rows.append(("정검출" if same else "오분류", int(true_labels[t]), int(label), round(float(score), 3), v))
            outline(img, mask, GREEN if same else ORANGE, f"{label} {score:.2f}")
        else:
            rows.append(("오검출", 0, int(label), round(float(score), 3), None))
            outline(img, mask, RED, f"{label} {score:.2f}")
    for t in set(range(len(true_labels))) - {t for t, _ in pairs.values()}:
        rows.append(("미검출", int(true_labels[t]), 0, None, None))
        outline(img, true_masks[t], BLUE, f"{true_labels[t]} missed")
    return img, rows


def evaluate(model, classes: dict[int, str], shots: list[str], dev, out_dir: Path, load=load_photo) -> dict:
    """검증용 사진 shots를 모델로 돌려 네 가지를 세고, 그림과 summary.txt, cases.csv를 out_dir에 저장한다. 4_experiment.py도 이 함수를 쓴다. load는 사진을 읽는 함수다(5b_shift_test.py가 바꾼 사진을 넣을 때 쓴다)."""
    names = {**classes, 0: "미검출"}  # 표의 0번 열 = 모델이 못 찾은 것
    table = np.zeros((max(classes) + 1, max(classes) + 1), int)  # [정답, 예측], 0번 행 = 오검출
    ious, cases = [], []  # cases: (사진, 종류, 정답 클래스, 모델 클래스, 점수)
    out_dir.mkdir(parents=True, exist_ok=True)
    for shot in shots:
        img, rows = judge_photo(model, dev, shot, load)
        cv2.imwrite(str(out_dir / f"{shot}.png"), img)
        for kind, true, pred, score, v in rows:
            table[true, pred] += 1
            cases.append((shot, kind, true, pred, "" if score is None else score))
            ious += [] if v is None else [v]

    rows = list(classes)
    correct = sum(table[k, k] for k in rows)
    confused = sum(table[t, p] for t in rows for p in rows if t != p)
    missed, false = table[1:, 0].sum(), table[0, 1:].sum()
    lines = [
        f"검증용 사진 {len(shots)}장, 정답 물체 {table[1:].sum()}개",
        f"정검출 {correct}, 오분류 {confused}, 미검출 {missed}, 오검출 {false}",
        f"짝지은 물체의 마스크 평균 IoU {np.mean(ious):.2f}" if ious else "짝지은 물체 없음",
        "",
        "행 = 정답, 열 = 모델 (0행 = 정답에 없는데 찾은 것)",
        "\t" + "\t".join(names[p] for p in rows + [0]),
    ]
    lines += [names[t] + "\t" + "\t".join(str(table[t, p]) for p in rows + [0]) for t in rows]
    lines.append("오검출\t" + "\t".join(str(table[0, p]) for p in rows) + "\t-")
    text = "\n".join(lines)
    (out_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    with open(out_dir / "cases.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["shot", "kind", "true_class", "pred_class", "score"])
        writer.writerows(cases)
    return {
        "text": text,
        "correct": int(correct),
        "confused": int(confused),
        "missed": int(missed),
        "false": int(false),
        "mean_iou": float(np.mean(ious)) if ious else None,
    }


def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    if (OUT_DIR / "summary.txt").exists():
        out = OUT_DIR.as_posix()
        print(f"주의: {out} 폴더에 지난 결과가 있고, 이번 실행이 덮어씁니다. 남기려면 다음부터 실행하기 전에 `mv {out} {out}_0.5`처럼 폴더 이름을 바꿔 두세요.")
    result = evaluate(model, classes, load_split()["val"], dev, OUT_DIR)
    print(result["text"])
    print(f"그림: {OUT_DIR.as_posix()}/ 폴더")


if __name__ == "__main__":
    main()
