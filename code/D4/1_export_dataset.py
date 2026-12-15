"""D4 실습 — D3 라벨을 학습 파일로 내보낸다. 사진 한 장 = 컬러 + 물체마다 마스크와 클래스 번호.

실행: python 1_export_dataset.py   (code/D4 폴더에서. D3 폴더는 바로 옆 ../D3)
연습: python 1_export_dataset.py sample   (python 0_make_sample.py가 만든 sample/d3의 연습 사진과 라벨을 읽고, 결과를 sample/dataset에 쓴다. 실제 dataset은 건드리지 않는다. D3 라벨링은 필요 없다)
결과: dataset/s000.npz ..., dataset/classes.json, dataset/split.json  (photo_dataset.py 참고)
      dataset/export_report.json  (뺀 사진과 이유, 클래스별 학습·검증용 개수. 제출 파일)

마스크는 D3 contour 파일에서 바로 가져오지 않는다. contour 파일은 잘라 낸 조각이라 사진 안 위치가 없다.
그래서 원본 depth 사진을 D3의 find_objects.py로 다시 찾고, contour 번호(s003_2의 2)로 라벨과 짝을 맞춘다.
다시 찾은 마스크를 contour 파일의 마스크와 비교해서, 다르면 그 사진을 뺀다.

나누기: 남은 사진을 번호 순서대로 GROUP(4)장씩 촬영 묶음으로 묶고, 묶음 4개마다 1개를 통째로 검증용으로 둔다(묶음이 4개 미만이면 마지막 묶음).
검증용 묶음 앞뒤 1장은 학습에도 검증에도 쓰지 않는다(완충). 한 자리에서 연달아 찍은 닮은 사진이 두 쪽에 갈라 들어가면 검증 점수가 실제보다 좋게 나온다.
옛 방식(5장마다 1장)은 photo_dataset.py의 split_leak이고, 4_experiment.py split=leak 실험에서만 쓴다.

이런 사진은 학습에서 통째로 뺀다:
- x로 뺀 contour(excluded)나 라벨을 안 붙인 contour(blobs)가 있는 사진. 이름 없는 물체가 남으면 모델이 그 물체를 배경으로 배운다
- 다시 찾은 contour가 contour 파일과 다른 사진. D3에서 자른 뒤 H_MIN, MIN_AREA를 바꿨으면 이렇게 된다
"""

import importlib
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from photo_dataset import DATA_DIR, GROUP, PRACTICE, WORK_DIR, min_gap, split_group

D3_DIR = Path("../D3")
for name in ("find_objects.py", "2_crop_blobs.py"):
    path = D3_DIR / name
    if not path.exists():
        raise SystemExit(f"{path.as_posix()}가 없습니다. 터미널이 code/D4 폴더인지 확인하고 `cd code/D4`로 옮긴 뒤 다시 실행하세요. 폴더가 맞으면 D3 파일이 있는지 확인하세요.")
    if "_" * 4 in path.read_text(encoding="utf-8") and not (PRACTICE and name == "2_crop_blobs.py"):  # 연습은 MARGIN만 읽으므로 D3 빈칸을 안 채웠어도 된다
        raise SystemExit(f"{path.as_posix()}에 채우지 않은 빈칸이 있습니다. D3에서 이 파일의 빈칸을 채운 뒤 다시 실행하세요.")
sys.path.insert(0, str(D3_DIR))  # D3 폴더의 파일을 가져온다
find_objects = importlib.import_module("find_objects").find_objects  # D3 조 값(H_MIN, MIN_AREA) 그대로
MARGIN = importlib.import_module("2_crop_blobs").MARGIN  # D3에서 자른 것과 같은 여백으로 비교한다

SHOT_DIR = WORK_DIR / "d3" if PRACTICE else D3_DIR / "captures"  # 연습이면 0_make_sample.py가 만든 사진
D3_WORK_DIR = SHOT_DIR if PRACTICE else D3_DIR  # blobs, labels, excluded 폴더가 있는 곳
LABEL_DIR = D3_WORK_DIR / "labels"


def blob_id(path: Path) -> tuple[str, int]:
    """s003_2.npz -> ("s003", 2)."""
    shot, k = path.stem.split("_")
    return shot, int(k)


def read_labels() -> tuple[dict[int, str], dict[tuple[str, int], int]]:
    """labels/번호_이름 폴더에서 (클래스 번호 → 이름, (사진, contour 번호) → 클래스 번호)를 읽는다."""
    classes, labels = {}, {}
    for folder in sorted(LABEL_DIR.iterdir()):
        if not folder.is_dir():
            continue
        k, name = folder.name.split("_", 1)
        classes[int(k)] = name
        for p in folder.glob("*.npz"):
            labels[blob_id(p)] = int(k)
    return classes, labels


def stored_mask(shot: str, k: int, label: int, classes: dict[int, str]) -> np.ndarray:
    with np.load(LABEL_DIR / f"{label}_{classes[label]}" / f"{shot}_{k}.npz") as data:
        return data["mask"]


def rebuild(shot: str, floor: np.ndarray, blobs: dict[int, int], classes: dict[int, str]):
    """사진 한 장의 (컬러, 마스크들, 클래스 번호들)을 만든다. 맞지 않으면 (None, 이유)."""
    number = shot[1:]
    depth = cv2.imread(str(SHOT_DIR / f"depth_{number}.tiff"), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(SHOT_DIR / f"color_{number}.png"))
    if depth is None or color is None:
        return None, "컬러·depth 파일이 없음"
    objects, _ = find_objects(floor, depth)
    if sorted(blobs) != list(range(len(objects))):
        return None, f"다시 찾은 contour {len(objects)}개, 라벨 {len(blobs)}개. H_MIN, MIN_AREA를 바꿨는지 확인"
    rows, cols = depth.shape
    masks = np.zeros((len(objects), rows, cols), np.uint8)
    for k, o in enumerate(objects):
        cv2.drawContours(masks[k], [o["contour"]], -1, 1, cv2.FILLED)
        x, y, w, h = cv2.boundingRect(o["contour"])
        x0, y0 = max(x - MARGIN, 0), max(y - MARGIN, 0)
        x1, y1 = min(x + w + MARGIN, cols), min(y + h + MARGIN, rows)
        if not np.array_equal(masks[k, y0:y1, x0:x1] * 255, stored_mask(shot, k, blobs[k], classes)):
            return None, f"{k}번 contour 모양이 contour 파일과 다름. H_MIN, MIN_AREA를 바꿨는지 확인"
    labels = np.array([blobs[k] for k in range(len(objects))], np.int64)
    return (color, masks, labels), ""


def main() -> None:
    floor = cv2.imread(str(SHOT_DIR / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if floor is None or not LABEL_DIR.is_dir():
        how = "python 0_make_sample.py를 먼저 하세요" if PRACTICE else "D3 라벨링을 먼저 끝내세요"
        raise SystemExit(f"{SHOT_DIR.as_posix()}/floor_depth.tiff나 {LABEL_DIR.as_posix()} 폴더가 없습니다. {how}.")
    classes, labels = read_labels()
    if len(classes) < 2:
        raise SystemExit(f"클래스가 2개 이상이어야 학습할 수 있습니다. {LABEL_DIR.as_posix()} 폴더를 확인하세요.")
    left_out = {blob_id(p)[0] for d in ("excluded", "blobs") for p in (D3_WORK_DIR / d).glob("*.npz")}

    per_shot: dict[str, dict[int, int]] = {}
    for (shot, k), label in labels.items():
        per_shot.setdefault(shot, {})[k] = label

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for old in DATA_DIR.glob("s*.npz"):  # 다시 내보낼 때 지난 결과가 섞이지 않게
        old.unlink()
    kept, skipped = [], []
    for shot in sorted(per_shot.keys() | left_out):
        if shot in left_out:
            skipped.append((shot, "x로 뺐거나 라벨을 안 붙인 contour가 있음"))
            continue
        photo, reason = rebuild(shot, floor, per_shot[shot], classes)
        if photo is None:
            skipped.append((shot, reason))
            continue
        color, masks, shot_labels = photo
        np.savez_compressed(DATA_DIR / f"{shot}.npz", color=color, masks=masks, labels=shot_labels)
        kept.append((shot, shot_labels))

    kept_names = [shot for shot, _ in kept]
    split = split_group(kept_names)  # 촬영 묶음 단위로 나눈다. 연달아 찍은 사진이 학습용과 검증용에 갈라 들어가지 않게
    counts = {"train": Counter(), "val": Counter()}
    for shot, shot_labels in kept:
        for part, counter in counts.items():
            if shot in split[part]:
                counter.update(shot_labels.tolist())
    (DATA_DIR / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA_DIR / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    report = {
        "kept_photos": len(kept),
        "train_photos": len(split["train"]),
        "val_photos": len(split["val"]),
        "split": {
            "method": "group",
            "group": GROUP,
            "buffer_photos": split["buffer"],
            "min_gap": min_gap(kept_names, split) if split["train"] and split["val"] else 0,
        },
        "skipped": [{"shot": shot, "reason": reason} for shot, reason in skipped],
        "classes": {
            str(k): {"name": name, "train": counts["train"][k], "val": counts["val"][k]} for k, name in classes.items()
        },
    }
    (DATA_DIR / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for shot, reason in skipped:
        print(f"{shot}: 뺌: {reason}")
    print(f"내보낸 사진: {len(kept)}장 (학습 {len(split['train'])}, 검증용 {len(split['val'])}, 완충 {len(split['buffer'])}), 뺀 사진: {len(skipped)}장")
    print(f"검증용 {split['val']}, 완충(학습에도 검증에도 안 씀) {split['buffer']}")
    print(f"검증용과 가장 가까운 학습 사진의 순번 차이: {report['split']['min_gap']}")
    for k, name in classes.items():
        print(f"  {k} {name}: 학습 {counts['train'][k]}개, 검증용 {counts['val'][k]}개")
    if not split["train"] or not split["val"]:
        for old in (*DATA_DIR.glob("s*.npz"), DATA_DIR / "classes.json", DATA_DIR / "split.json"):  # 2_train_maskrcnn.py가 모자란 데이터로 학습하지 않게
            old.unlink(missing_ok=True)
        raise SystemExit(f"학습용과 검증용 사진이 모두 있어야 합니다. 사진을 더 찍어 D3를 다시 하세요. 학습 파일은 지웠으니 2_train_maskrcnn.py{' sample은' if PRACTICE else '는'} 아직 실행하지 마세요.")


if __name__ == "__main__":
    main()
