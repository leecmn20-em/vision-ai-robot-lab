"""D4 실습 — 학습용 사진 수만 바꾼 실험(fraction=)을 사진 수 순서로 놓고, 사진을 더 찍으면 점수가 오를지 본다.

실행: python 4b_data_curve.py   (code/D4 폴더에서. 다시 학습하지 않는다. 먼저 아래 실험과 3_evaluate.py를 해 둔다)
        python 4_experiment.py q1 fraction=0.25
        python 4_experiment.py half fraction=0.5     (실습 3에서 이미 했으면 다시 안 한다)
        python 4_experiment.py q3 fraction=0.75
연습: 명령 끝에 sample
화면: 학습용 사진 수마다 네 수, 정밀도, 재현율, 마지막 손실. 맨 아래 줄이 기준(사진 전부)이다
결과: data_curve.txt, data_curve.png (가로 = 학습용 사진 수, 세로 = 0~1. 굵은 검은 선 recall = 재현율, 주황 선 precision = 정밀도)
읽는 법: 사진 수가 늘 때 재현율과 정밀도가 아직 오르고 있으면 사진을 더 찍을 이유가 있다. 이미 평평하면 사진 수가 아니라 라벨이나 촬영 조건을 본다.
        실험 하나는 학습 한 번의 값이다. 같은 조건으로 다시 학습해도 오검출 몇 개는 달라지므로(again 실험), 줄 사이의 작은 차이는 사진 수의 효과라고 말하지 않는다.
"""

import csv
import importlib
import json

import cv2
import numpy as np

from photo_dataset import WORK_DIR, load_split

compare_mod = importlib.import_module("6_compare")

TXT_PATH, PNG_PATH = WORK_DIR / "data_curve.txt", WORK_DIR / "data_curve.png"
WIDTH, HEIGHT = 900, 560  # 그림 크기 px
LEFT, RIGHT, TOP, BOTTOM = 70, 170, 30, 55  # 그래프 둘레 여백 px (오른쪽은 범례 자리)
BLACK, GRAY, ORANGE = (0, 0, 0), (200, 200, 200), (0, 140, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def last_loss(folder) -> str:
    """train_log.csv의 마지막 바퀴 손실. 파일이 없으면 —."""
    path = folder / "train_log.csv"
    if not path.exists():
        return "—"
    with open(path, newline="", encoding="utf-8") as f:
        losses = [row["loss"] for row in csv.DictReader(f)]
    return f"{float(losses[-1]):.3f}" if losses else "—"


def read_rows() -> list[dict]:
    """학습용 사진 수만 바꾼 실험과 기준. 사진 수가 적은 것부터."""
    base = compare_mod.read_summary(WORK_DIR / "results") or compare_mod.read_summary(WORK_DIR / "results_0.5")
    if base is None:
        raise SystemExit("기준 결과(results/summary.txt)가 없습니다. 3_evaluate.py를 먼저 실행하세요.")
    rows = [{"name": "기준", "photos": len(load_split()["train"]), "loss": last_loss(WORK_DIR), **base}]
    for path in sorted((WORK_DIR / "exp").glob("*/result.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        if list(info["options"]) == ["fraction"]:
            rows.append({"name": info["name"], "photos": info["train_photos"], "loss": last_loss(path.parent), **{k: info[k] for k in ("correct", "confused", "missed", "false")}})
    return sorted(rows, key=lambda r: r["photos"])


def draw(points: list[tuple[int, float | None, float | None]]) -> np.ndarray:
    """가로 = 학습용 사진 수, 세로 = 0~1. points는 (사진 수, 재현율, 정밀도)."""
    img = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    most = max(n for n, _, _ in points)

    def at(photos: float, value: float) -> tuple[int, int]:
        return round(LEFT + photos / most * (WIDTH - LEFT - RIGHT)), round(HEIGHT - BOTTOM - value * (HEIGHT - TOP - BOTTOM))

    for k in range(6):
        y = at(0, k / 5)[1]
        cv2.line(img, (LEFT, y), (WIDTH - RIGHT, y), GRAY, 1)
        cv2.putText(img, f"{k / 5:.1f}", (LEFT - 45, y + 5), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    for n, _, _ in points:
        x = at(n, 0)[0]
        cv2.line(img, (x, HEIGHT - BOTTOM), (x, HEIGHT - BOTTOM + 5), BLACK, 1)
        cv2.putText(img, str(n), (x - 8, HEIGHT - BOTTOM + 22), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    cv2.rectangle(img, (LEFT, TOP), (WIDTH - RIGHT, HEIGHT - BOTTOM), BLACK, 1)
    cv2.putText(img, "train photos", ((LEFT + WIDTH - RIGHT) // 2 - 55, HEIGHT - 12), FONT, 0.6, BLACK, 1, cv2.LINE_AA)
    for i, (name, column, color, thick) in enumerate((("recall", 1, BLACK, 4), ("precision", 2, ORANGE, 2))):
        line = np.array([at(p[0], p[column]) for p in points if p[column] is not None], np.int32)
        if len(line):
            cv2.polylines(img, [line], False, color, thick, cv2.LINE_AA)
            for x, y in line:
                cv2.circle(img, (int(x), int(y)), thick + 3, color, -1, cv2.LINE_AA)
        y = TOP + 20 + i * 26
        cv2.line(img, (WIDTH - RIGHT + 12, y - 5), (WIDTH - RIGHT + 42, y - 5), color, thick)
        cv2.putText(img, name, (WIDTH - RIGHT + 50, y), FONT, 0.5, BLACK, 1, cv2.LINE_AA)
    return img


def main() -> None:
    rows = read_rows()
    lines, points = ["학습용 사진\t이름\t정검출\t오분류\t미검출\t오검출\t정밀도\t재현율\t마지막 손실"], []
    for r in rows:
        precision, recall = compare_mod.rates(r)
        points.append((r["photos"], recall, precision))
        lines.append(f"{r['photos']}\t{r['name']}\t{r['correct']}\t{r['confused']}\t{r['missed']}\t{r['false']}\t{compare_mod.show(precision)}\t{compare_mod.show(recall)}\t{r['loss']}")
    text = "\n".join(lines)
    print(text)
    TXT_PATH.write_text(text + "\n", encoding="utf-8")
    cv2.imwrite(str(PNG_PATH), draw(points))
    print(f"저장: {TXT_PATH.as_posix()}, 그림 {PNG_PATH.as_posix()} (굵은 검은 선 = 재현율, 주황 선 = 정밀도)")
    if len(rows) < 3:
        print("사진 수가 다른 실험이 2개 미만입니다. python 4_experiment.py q1 fraction=0.25, python 4_experiment.py q3 fraction=0.75를 해 두면 줄이 더해집니다.")


if __name__ == "__main__":
    main()
