"""D3 실습 4 — contour를 하나씩 보여 주고, 숫자 키로 클래스를 정해 폴더로 옮긴다.
실행: python 3_label_blobs.py
연습: python 3_label_blobs.py sample   (python 2_crop_blobs.py sample로 만든 captures/sample/blobs의 contour를 captures/sample/labels, excluded로 옮긴다)
조작 (영상 창을 한 번 클릭한 뒤 누른다):
  1~9  그 번호 클래스로 옮긴다 (labels/번호_이름/)
  x    제외 규칙에 해당한다 (excluded/)
  z    바로 전에 옮긴 contour를 되돌린다
  q    끝낸다. 다시 실행하면 남은 contour부터 이어 한다
창 위쪽 글자: 파일 이름, 남은 개수(left), 높이(h, mm). edge가 보이면 화면 가장자리에 닿은 contour다.
초록 선이 이번에 판단할 contour다. 선 밖에 보이는 다른 물체는 보지 않는다.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# TODO(고치기): 정한 클래스 표대로 번호와 이름을 적는다. 클래스 수만큼 줄을 늘리거나 줄인다.
CLASSES = {
    1: "전담",
    2: "박스",
}

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제 blobs, labels, excluded는 건드리지 않는다
if PRACTICE:
    CLASSES = {1: "상자", 2: "원통", 3: "판"}  # 연습 사진의 물체 3종. 우리 조 CLASSES와 상관없이 이 3종으로 붙인다
WORK_DIR = Path("captures/sample") if PRACTICE else Path(".")  # blobs, labels, excluded 폴더가 있는 곳
BLOB_DIR = WORK_DIR / "blobs"
LABEL_DIR = WORK_DIR / "labels"
EXCLUDE_DIR = WORK_DIR / "excluded"
WINDOW = "label"
VIEW = 480  # px. contour를 이 크기 안에 맞춰 키워 보여 준다
RED, BLACK = (0, 0, 255), (0, 0, 0)


def view(data, name: str, left: int) -> np.ndarray:
    """contour 하나를 키우고 윤곽선과 안내 글자를 얹은 화면."""
    color = data["color"]
    scale = VIEW / max(color.shape[:2])
    img = cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize(data["mask"], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (0, 255, 0), 2)
    canvas = np.full((img.shape[0] + 40, max(img.shape[1], VIEW), 3), 255, np.uint8)
    canvas[40:, : img.shape[1]] = img
    edge = bool(data["edge"])
    info = f"{name}  left {left}  h {float(data['height_mm']):.0f}mm" + ("  edge" if edge else "")
    cv2.putText(canvas, info, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED if edge else BLACK, 2)
    return canvas


def print_counts() -> None:
    for k, name in CLASSES.items():
        print(f"  {k} {name}: {len(list((LABEL_DIR / f'{k}_{name}').glob('*.npz')))}개")
    print(f"  제외: {len(list(EXCLUDE_DIR.glob('*.npz')))}개")
    # 제외한 contour가 하나라도 든 사진은 D4 학습에서 통째로 빠진다
    out = {p.name.split("_")[0] for p in EXCLUDE_DIR.glob("*.npz")}
    shots = {p.name[6:9] for p in (WORK_DIR if PRACTICE else Path("captures")).glob("color_*.png")}
    print(f"  제외한 contour가 든 사진: {len(out)}장, D4에 쓸 사진 {len(shots) - len(out)}장 / 전체 {len(shots)}장")
    print(f"  남은 contour: {len(list(BLOB_DIR.glob('*.npz')))}개")


def main() -> None:
    if any("____" in name for name in CLASSES.values()):
        raise SystemExit("3_label_blobs.py 맨 위 CLASSES를 정한 클래스 표대로 채우세요.")
    targets = {str(k): LABEL_DIR / f"{k}_{name}" for k, name in CLASSES.items()}
    targets["x"] = EXCLUDE_DIR
    for d in targets.values():
        d.mkdir(parents=True, exist_ok=True)
    todo = sorted(BLOB_DIR.glob("*.npz"))
    if not todo:
        if any(LABEL_DIR.rglob("*.npz")) or any(EXCLUDE_DIR.glob("*.npz")):
            raise SystemExit(f"{BLOB_DIR.as_posix()} 폴더에 남은 contour가 없습니다. 이미 모두 라벨링했습니다. 4_review_labels.py{' sample' if PRACTICE else ''}로 점검하세요.")
        raise SystemExit(f"{BLOB_DIR.as_posix()} 폴더에 contour가 없습니다. cd code/D3 폴더에서 2_crop_blobs.py{' sample을' if PRACTICE else '를'} 먼저 실행하세요.")

    print("키: " + ", ".join(f"{k}={name}" for k, name in CLASSES.items()) + ", x=제외, z=되돌리기, q=끝")
    moved: list[tuple[Path, Path]] = []  # (원래 자리, 옮긴 자리)
    i = 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    while i < len(todo):
        with np.load(todo[i]) as data:  # 파일을 닫은 뒤에 옮긴다
            cv2.imshow(WINDOW, view(data, todo[i].stem, len(todo) - i))
        key = cv2.waitKey(0) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # 창을 닫았다
            break
        key = chr(key).lower()
        if key in ("q", "\x1b"):
            break
        if key == "z" and moved:
            src, dst = moved.pop()
            dst.rename(src)
            i -= 1
        elif key in targets:
            dst = targets[key] / todo[i].name
            todo[i].rename(dst)
            moved.append((todo[i], dst))
            i += 1
    cv2.destroyAllWindows()
    print("클래스마다 contour 수:")
    print_counts()


if __name__ == "__main__":
    main()
