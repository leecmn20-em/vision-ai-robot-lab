"""D4 실습 — 조건 하나만 바꿔 처음부터 다시 학습하고, 같은 방식으로 평가해서 exp/이름 폴더에 저장한다.

실행: python 4_experiment.py 이름 [조건]   (2_train_maskrcnn.py, 3_evaluate.py를 먼저 해 본 뒤. code/D4 폴더에서)
조건은 한 번에 하나만 준다:
  split=leak      검증용을 옛 방식(5장마다 1장)으로 고른다. 검증용 사진의 이웃 사진이 학습에 들어간다
  split=trainval  검증용 사진까지 학습에 넣고, 같은 검증용 사진으로 평가한다
  fraction=0.5    학습용 사진을 절반만 쓴다 (고르게 골라서)
  mislabel=0.2    학습용 물체의 20%에 일부러 다른 클래스 번호를 붙인다
  rgbswap         학습용 사진의 색 채널 순서를 BGR 그대로 모델에 넣는다 (평가는 정상 순서)
  drop=2          학습용 사진에서 2번 클래스 물체의 정답을 지운다 (사진에는 물체가 남는다)
  seed=1          사진·라벨·학습 값은 기준 그대로 두고 난수 씨앗만 바꾼다 (새로 붙인 층의 처음 값과 사진 순서가 달라진다)
조건이 없으면 기준과 같은 조건이다(같은 값이 나오는지 확인용). 학습 값(EPOCHS, BATCH, LR)은 2_train_maskrcnn.py의 값 그대로이고, SEED는 seed= 조건을 줄 때만 바뀐다.
연습: 명령 끝에 sample (sample/exp/이름에 저장한다). GPU가 없으면 --cpu
결과: exp/이름/summary.txt, cases.csv, train_log.csv, result.json, 검증용 사진 그림. 시간은 2_train_maskrcnn.py와 3_evaluate.py를 합친 만큼 걸린다
"""

import importlib
import json
import sys

import numpy as np

from detector import device
from photo_dataset import WORK_DIR, load_classes, load_photo, load_split, split_leak

train_mod = importlib.import_module("2_train_maskrcnn")
eval_mod = importlib.import_module("3_evaluate")

KINDS = {"split": str, "fraction": float, "mislabel": float, "rgbswap": bool, "drop": int, "seed": int}
SEED = 0


def parse(args: list[str]) -> dict:
    """`키=값` 조건을 읽는다. rgbswap은 값 없이 쓴다."""
    options = {}
    for a in args:
        key, _, value = a.partition("=")
        if key not in KINDS:
            raise SystemExit(f"모르는 조건 {a}. 쓸 수 있는 조건: {', '.join(KINDS)}")
        options[key] = True if KINDS[key] is bool else KINDS[key](value)
    if len(options) > 1:
        raise SystemExit("조건은 한 번에 하나만 줍니다. 다른 조건은 다른 이름으로 따로 실험하세요.")
    if options.get("split") not in (None, "leak", "trainval"):
        raise SystemExit("split은 leak이나 trainval이다.")
    return options


def pick_split(options: dict) -> dict[str, list[str]]:
    """이 실험의 학습용·검증용 사진."""
    split = load_split()
    kind = options.get("split")
    if kind is None:
        return split
    every = sorted(split["train"] + split["val"] + split["buffer"])  # 내보낸 사진 전체, 번호 순
    if kind == "leak":
        return split_leak(every)
    return {"train": sorted(split["train"] + split["val"]), "val": split["val"], "buffer": []}


def take_evenly(photos: list, fraction: float) -> list:
    """사진을 번호 순서에서 고르게 골라 fraction만큼만 남긴다."""
    n = max(1, round(len(photos) * fraction))
    return [photos[i] for i in np.unique(np.linspace(0, len(photos) - 1, n).round().astype(int))]


def mislabel(photos: list, classes: dict[int, str], rate: float) -> list:
    """물체의 rate만큼 클래스 번호를 바로 다음 번호로 바꾼다 (마지막 번호는 1번으로)."""
    rng = np.random.default_rng(SEED)
    total = sum(len(labels) for _, _, labels in photos)
    flip = set(rng.choice(total, size=round(total * rate), replace=False).tolist())
    out, k = [], 0
    for color, masks, labels in photos:
        new = labels.copy()
        for i in range(len(new)):
            if k in flip:
                new[i] = new[i] % max(classes) + 1
            k += 1
        out.append((color, masks, new))
    return out


def drop_class(photos: list, number: int) -> list:
    """number번 클래스 물체의 정답을 지운다. 물체가 하나도 안 남은 사진은 뺀다."""
    out = []
    for color, masks, labels in photos:
        keep = labels != number
        if keep.any():
            out.append((color, masks[keep], labels[keep]))
    return out


def prepare(photos: list, classes: dict[int, str], options: dict) -> list:
    """조건에 맞게 학습용 사진을 바꾼다."""
    if "fraction" in options:
        photos = take_evenly(photos, options["fraction"])
    if "mislabel" in options:
        photos = mislabel(photos, classes, options["mislabel"])
    if "drop" in options:
        photos = drop_class(photos, options["drop"])
    if options.get("rgbswap"):
        photos = [(np.ascontiguousarray(color[:, :, ::-1]), masks, labels) for color, masks, labels in photos]
    return photos


def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """두 마스크가 겹친 정도(0~1). 3_evaluate.py의 iou()와 같은 값을 넓이의 합으로 구한다."""
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum() - inter
    return float(inter / total) if total else 0.0


def ready_iou() -> None:
    """3_evaluate.py의 iou() 빈칸은 실습 4에서 채운다. 그 전에 실험을 돌려도 평가가 되도록, 빈칸이 비어 있으면 overlap_ratio()로 평가한다."""
    one = np.ones((1, 1), bool)
    try:
        eval_mod.iou(one, one)
    except NameError:
        eval_mod.iou = overlap_ratio
        print("3_evaluate.py의 iou() 빈칸이 아직 비어 있어 4_experiment.py 안의 같은 계산으로 평가합니다 (빈칸은 실습 4에서 채웁니다).")


def main() -> None:
    names = [a for a in sys.argv[1:] if "=" not in a and not a.startswith("--") and a not in ("sample", "rgbswap")]
    if not names:
        raise SystemExit("실험 이름을 주세요. 예: python 4_experiment.py half fraction=0.5")
    name, options = names[0], parse([a for a in sys.argv[1:] if "=" in a or a == "rgbswap"])
    dev = device()
    if dev.type == "cpu" and "--cpu" not in sys.argv:
        raise SystemExit("GPU 없이는 학습하지 않습니다. GPU 설치를 확인하세요. 그래도 CPU로 돌리려면 --cpu를 붙입니다.")
    ready_iou()
    classes, split = load_classes(), pick_split(options)
    photos = prepare([load_photo(s) for s in split["train"]], classes, options)
    out_dir = WORK_DIR / "exp" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"실험 {name} {options or '(조건 없음)'}: 학습용 사진 {len(photos)}장 (물체 {sum(len(lab) for _, _, lab in photos)}개), 검증용 {len(split['val'])}장")
    model = train_mod.train(photos, classes, dev, out_dir / "train_log.csv", options.get("seed", train_mod.SEED))
    model.eval()
    result = eval_mod.evaluate(model, classes, split["val"], dev, out_dir)
    print(result["text"])
    saved = {
        "name": name,
        "options": options,
        "train_photos": len(photos),
        "val_photos": len(split["val"]),
        "correct": result["correct"],
        "confused": result["confused"],
        "missed": result["missed"],
        "false": result["false"],
        "mean_iou": result["mean_iou"],
    }
    (out_dir / "result.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {out_dir.as_posix()}/ (python 6_compare.py로 기준과 나란히 본다)")


if __name__ == "__main__":
    main()
