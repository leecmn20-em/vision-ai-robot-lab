"""D4 — 1_export_dataset.py가 만든 dataset 폴더를 읽는다. 2_train_maskrcnn.py와 3_evaluate.py가 같이 쓴다.

dataset 폴더:
  s000.npz      사진 한 장 — color(BGR, uint8), masks(물체 수 × 세로 × 가로, 물체 1·나머지 0), labels(물체마다 클래스 번호)
  classes.json  클래스 번호와 이름 (D3 labels 폴더 이름에서 읽은 것)
  split.json    학습용(train)·검증용(val) 사진 이름, 학습에도 검증에도 안 쓰는 완충 사진(buffer)
  export_report.json  뺀 사진과 이유, 클래스별 개수 (읽지 않는다. 제출 파일)

연습(명령 끝에 sample): dataset, model.pt, train_log.csv, results를 모두 sample 폴더 안에 만들고 읽는다. 실제 파일은 건드리지 않는다.
"""

import json
import sys
from pathlib import Path

import numpy as np

PRACTICE = "sample" in sys.argv[1:]  # D3 연습 라벨로 연습: 실제 dataset, model.pt, train_log.csv, results는 건드리지 않는다. 2_train_maskrcnn.py의 --cpu와 같이 줘도 sample을 놓치지 않게 자리를 따지지 않는다
WORK_DIR = Path("sample") if PRACTICE else Path(".")  # dataset, model.pt, train_log.csv, results가 있는 곳
DATA_DIR = WORK_DIR / "dataset"


VAL_EVERY = 5  # 옛 방식(split_leak): 남은 사진을 번호 순으로 세어 5장마다 1장을 검증용으로 둔다
GROUP = 4  # 촬영 묶음: 번호가 이어지는 사진 이 장수를 한 묶음으로 본다. 한 자리에서 연달아 찍은 사진은 서로 닮았다
VAL_GROUP_EVERY = 4  # 묶음 4개마다 1개를 통째로 검증용으로 둔다 (묶음이 4개 미만이면 마지막 묶음)
BUFFER = 1  # 검증용 묶음 앞뒤로 이 장수만큼은 학습에도 검증에도 쓰지 않는다 (묶음 경계의 이웃 사진)


def split_leak(kept: list[str]) -> dict[str, list[str]]:
    """옛 방식. 5장마다 1장을 검증용으로 둔다. 검증용 사진의 앞뒤 사진이 학습용에 들어간다(누수)."""
    val = [s for i, s in enumerate(kept) if i % VAL_EVERY == VAL_EVERY - 1]
    return {"train": [s for s in kept if s not in val], "val": val, "buffer": []}


def split_group(kept: list[str]) -> dict[str, list[str]]:
    """촬영 묶음 단위로 나눈다. 검증용 묶음 통째와, 그 앞뒤 BUFFER장은 학습에서 뺀다."""
    n_groups = -(-len(kept) // GROUP)
    val_groups = {g for g in range(n_groups) if g % VAL_GROUP_EVERY == VAL_GROUP_EVERY - 1} or {n_groups - 1}
    val_idx = {i for i in range(len(kept)) if i // GROUP in val_groups}
    near = {j for i in val_idx for j in range(i - BUFFER, i + BUFFER + 1) if 0 <= j < len(kept)} - val_idx
    train_idx = set(range(len(kept))) - val_idx - near
    return {name: [kept[i] for i in sorted(idx)] for name, idx in (("train", train_idx), ("val", val_idx), ("buffer", near))}


def min_gap(kept: list[str], split: dict[str, list[str]]) -> int:
    """검증용 사진과 가장 가까운 학습용 사진의 번호 차이(kept 순서 기준). 1이면 이웃 사진이 학습에 들어 있다."""
    pos = {s: i for i, s in enumerate(kept)}
    return min(abs(pos[v] - pos[t]) for v in split["val"] for t in split["train"])


def read_json(name: str):
    """dataset 폴더의 json 파일을 읽는다. 없으면 어떻게 만드는지 알려 주고 멈춘다."""
    path = DATA_DIR / name
    if not path.exists():
        raise SystemExit(
            f"{path.as_posix()}이 없습니다. code/D4 폴더에서 python 1_export_dataset.py{' sample을' if PRACTICE else '를'} 먼저 실행하세요. "
            "예비 model.pt를 받았어도 이 단계는 필요합니다."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_classes() -> dict[int, str]:
    """클래스 번호 → 이름."""
    return {int(k): name for k, name in read_json("classes.json").items()}


def load_split() -> dict[str, list[str]]:
    """{"train": [사진 이름...], "val": [사진 이름...]}."""
    return read_json("split.json")


def shot_from_argv() -> str:
    """명령 끝에 사진 이름(예: s014)을 주면 그 사진, 안 주면 검증용 첫 사진. 더 해 보는 실습이 같이 쓴다."""
    names = [a for a in sys.argv[1:] if a != "sample" and not a.startswith("--")]
    shot = names[0] if names else load_split()["val"][0]
    if not (DATA_DIR / f"{shot}.npz").exists():
        raise SystemExit(f"{(DATA_DIR / shot).as_posix()}.npz가 없습니다. 사진 이름은 dataset 폴더의 파일 이름(예: s014)으로 줍니다.")
    return shot


def load_photo(shot: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """사진 한 장의 (컬러, 물체 마스크들, 클래스 번호들)."""
    with np.load(DATA_DIR / f"{shot}.npz") as data:
        return data["color"], data["masks"], data["labels"]


def mask_box(mask: np.ndarray) -> list[float]:
    """마스크를 감싸는 상자 [x0, y0, x1, y1] (px). Mask R-CNN은 마스크와 함께 상자도 정답으로 받는다."""
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
