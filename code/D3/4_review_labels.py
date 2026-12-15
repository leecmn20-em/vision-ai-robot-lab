"""D3 실습 5 — 클래스마다 contour를 한 장에 모아 review 폴더에 그림으로 저장한다.

실행: python 4_review_labels.py
연습: python 4_review_labels.py sample   (captures/sample/labels, excluded를 읽고 그림을 captures/sample/review에 저장한다)
결과: review/1_이름.png, review/2_이름.png, ..., review/excluded.png
한 장에 다른 물체가 섞여 있으면 라벨이 틀린 것이다. 칸 아래 파일 이름을 보고,
그 npz 파일을 맞는 labels 폴더(또는 excluded)로 옮긴 뒤 다시 실행한다.
파일 이름이 빨간 칸은 화면 가장자리에 닿은 contour다.
그림을 저장한 뒤 클래스마다 contour 높이와 개수를 출력한다 (submit.py 맨 위의 값을 읽는다).
"""

import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import find_objects as fo
from submit import CLASS_HEIGHT_MM, OBJECTS_PER_SHOT, TARGET_PER_CLASS

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제 labels, excluded, review는 건드리지 않는다
WORK_DIR = Path("captures/sample") if PRACTICE else Path(".")  # labels, excluded, review 폴더가 있는 곳
LABEL_DIR = WORK_DIR / "labels"
EXCLUDE_DIR = WORK_DIR / "excluded"
OUT_DIR = WORK_DIR / "review"
TILE = 160  # px. contour 한 칸의 크기
COLS = 10  # 한 줄에 놓는 칸 수


def tile(path: Path) -> np.ndarray:
    """contour 하나를 TILE 크기 칸에 맞추고 아래에 파일 이름을 쓴다."""
    with np.load(path) as data:
        color, mask, edge = data["color"].copy(), data["mask"], bool(data["edge"])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(color, contours, -1, (0, 255, 0), 2)
    scale = (TILE - 8) / max(color.shape[:2])
    img = cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cell = np.full((TILE + 24, TILE, 3), 255, np.uint8)
    cell[4 : 4 + img.shape[0], 4 : 4 + img.shape[1]] = img
    cv2.putText(cell, path.stem, (4, TILE + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if edge else (0, 0, 0), 1)
    return cell


def sheet(paths: list[Path]) -> np.ndarray:
    cells = [tile(p) for p in paths]
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLS)  # 마지막 줄 빈칸 채우기
    return np.vstack([np.hstack(cells[r : r + COLS]) for r in range(0, len(cells), COLS)])


def shot_counts(folder: Path) -> Counter:
    """폴더 안 npz 파일 이름(s000_0.npz)에서 사진 이름별 contour 수를 센다."""
    return Counter(p.name.split("_")[0] for p in folder.rglob("*.npz"))


def failed_shots() -> set[str]:
    """shot_tags.csv에서 종류가 실패인 사진 이름(s005 등). 일부러 망가뜨린 사진이라 제외 비율 q에서 뺀다."""
    path = Path("shot_tags.csv")
    if PRACTICE or not path.exists():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("종류") or "").strip() == "실패"]
    return {f"s{int(m.group()):03d}" for r in rows if (m := re.search(r"\d+", r.get("사진") or ""))}


def median_height(path: Path) -> float:
    with np.load(path) as data:
        return float(np.median(data["height_mm"]))


def print_heights(classes: list[Path]) -> None:
    """클래스마다 라벨링한 contour의 높이. 가장 낮은 값이 H_MIN보다 높아야 그 클래스 contour가 잡힌다."""
    print(f"\nH_MIN {fo.H_MIN} mm, D3가 물체로 보는 가장 낮은 높이 OBJ_MIN_H {fo.OBJ_MIN_H} mm")
    for d in classes:
        heights = [median_height(f) for f in d.glob("*.npz")]
        if not heights:
            continue
        ruler = CLASS_HEIGHT_MM.get(int(d.name.split("_")[0]))
        ruler_text = f"자로 잰 높이 {ruler} mm, " if ruler is not None else ""
        print(f"  {d.name}: {ruler_text}contour 높이 중앙값 {np.median(heights):.1f} mm, 가장 낮은 값 {min(heights):.1f} mm (가장 낮은 값 − H_MIN = {min(heights) - fo.H_MIN:.1f} mm)")


def extra_shots(classes: list[Path], counts: dict[str, int]) -> str:
    """모자란 클래스를 채우려고 더 찍을 장수(대략)와 제외 비율 q. 클래스마다 한 장에 놓는 개수가 같다고 본다."""
    fail = failed_shots()  # 일부러 망가뜨린 실패 사진은 q에서 뺀다
    labeled = sum(c for d in classes for s, c in shot_counts(d).items() if s not in fail)
    dropped = sum(c for s, c in shot_counts(EXCLUDE_DIR).items() if s not in fail)
    q = dropped / (labeled + dropped) if labeled + dropped else 0  # 우리 조 contour 중 x로 제외한 비율
    if not OBJECTS_PER_SHOT:
        return f"제외 비율 q {q:.0%}, 추가로 찍을 장수 - (submit.py 맨 위 OBJECTS_PER_SHOT을 넣으면 센다)"
    # 제외한 contour가 든 사진은 못 쓰므로 한 장에서 클래스 하나가 쓸 만한 개수에 (1 − q)^k 를 곱한다
    per_class_shot = OBJECTS_PER_SHOT / len(counts) * (1 - q) ** OBJECTS_PER_SHOT
    extra = max(math.ceil(max(TARGET_PER_CLASS - c, 0) / per_class_shot) for c in counts.values())
    return f"제외 비율 q {q:.0%}, 추가로 찍을 장수(대략) {extra}"


def print_counts(classes: list[Path]) -> None:
    """클래스마다 개수. 제외한 contour가 든 사진은 D4 학습에서 통째로 빠지므로 그 사진의 contour는 세지 않는다."""
    out = set(shot_counts(EXCLUDE_DIR))
    counts = {d.name: sum(1 for f in d.glob("*.npz") if f.name.split("_")[0] not in out) for d in classes}
    print(f"\n클래스마다 개수 (D4에 쓸 사진 기준{f', 목표 {TARGET_PER_CLASS}개' if TARGET_PER_CLASS else ''})")
    for name, c in counts.items():
        lack = f" (모자람 {TARGET_PER_CLASS - c}개)" if TARGET_PER_CLASS and c < TARGET_PER_CLASS else ""
        print(f"  {name}: {c}개{lack}")
    if not (counts and TARGET_PER_CLASS):
        print("submit.py 맨 위 TARGET_PER_CLASS를 넣으면 모자란 수와 추가로 찍을 장수를 센다")
        return
    low, high = min(counts, key=counts.get), max(counts, key=counts.get)
    short = sum(max(TARGET_PER_CLASS - c, 0) for c in counts.values())
    print(f"가장 적은 {low} {counts[low]}개, 가장 많은 {high} {counts[high]}개, 모자란 수 합계 {short}개, {extra_shots(classes, counts)}")


def print_summary(folders: list[Path]) -> None:
    classes = [d for d in folders if d != EXCLUDE_DIR]
    print_heights(classes)
    print_counts(classes)


def main() -> None:
    if not LABEL_DIR.is_dir():
        raise SystemExit(f"{LABEL_DIR.as_posix()} 폴더가 없습니다. 3_label_blobs.py{' sample을' if PRACTICE else '를'} 먼저 실행하세요.")
    OUT_DIR.mkdir(exist_ok=True)
    folders = sorted(d for d in LABEL_DIR.iterdir() if d.is_dir())
    if EXCLUDE_DIR.is_dir():
        folders.append(EXCLUDE_DIR)
    for d in folders:
        paths = sorted(d.glob("*.npz"))
        if not paths:
            print(f"{d.name}: 0개")
            continue
        out = OUT_DIR / f"{d.name}.png"
        cv2.imencode(".png", sheet(paths))[1].tofile(out)  # cv2.imwrite는 한글 파일 이름을 저장하지 못한다
        print(f"{d.name}: {len(paths)}개, {out}")
    print_summary(folders)


if __name__ == "__main__":
    main()
