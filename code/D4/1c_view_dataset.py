"""D4 실습 — 내보낸 학습 파일(dataset 폴더)을 그림으로 확인한다. 모델이 배울 정답(마스크와 클래스 번호)이 사진과 맞는지 학습 전에 눈으로 본다.

실행: python 1c_view_dataset.py   (code/D4 폴더에서. 1_export_dataset.py를 먼저 실행한다. 모델도 GPU도 쓰지 않는다)
연습: 명령 끝에 sample
화면: 학습용·검증용·완충 사진 수, 클래스마다 물체 수와 마스크 넓이(px), 넓이가 같은 클래스의 다른 물체와 많이 다른 물체
결과: dataset_view 폴더에 사진마다 그림, dataset_view.png에 전체를 줄여 한 장으로 모은 그림
그림: 마스크를 클래스마다 다른 색 선으로 그리고 옆에 클래스 번호를 쓴다. 사진 테두리 색은 초록 = 학습용(train), 파랑 = 검증용(val), 회색 = 완충(buffer).
그림의 글자는 영어다(OpenCV는 한글을 그리지 못한다).
넓이가 많이 다른 물체는 틀렸다는 뜻이 아니다. 화면 끝에 걸렸거나, 두 물체가 한 덩어리로 잡혔거나, 클래스 번호를 잘못 붙였을 수 있으니 그림에서 찾아 본다.
"""

import cv2
import numpy as np

from photo_dataset import WORK_DIR, load_classes, load_photo, load_split

OUT_DIR = WORK_DIR / "dataset_view"
SHEET_PATH = WORK_DIR / "dataset_view.png"
BORDER = {"train": (0, 160, 0), "val": (220, 80, 0), "buffer": (150, 150, 150)}  # BGR
CLASS_COLORS = [(0, 0, 220), (0, 200, 255), (200, 0, 200), (255, 160, 0), (0, 255, 0), (255, 255, 0)]  # 클래스 번호 순서로 돌려 쓴다
FONT = cv2.FONT_HERSHEY_SIMPLEX
THUMB_W, COLS = 320, 5  # 모은 그림에서 사진 한 장의 가로 px, 한 줄에 놓는 장수
AREA_GAP = 0.3  # 넓이가 같은 클래스 중앙값과 이 비율 넘게 다르면 화면에 알린다


def draw_photo(shot: str, kind: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """사진 한 장에 마스크 선·클래스 번호·테두리를 그린다. (그림, [(클래스 번호, 마스크 넓이 px)])."""
    color, masks, labels = load_photo(shot)
    img, found = color.copy(), []
    for mask, label in zip(masks, labels):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        line = CLASS_COLORS[(int(label) - 1) % len(CLASS_COLORS)]
        cv2.drawContours(img, contours, -1, (0, 0, 0), 7)
        cv2.drawContours(img, contours, -1, line, 3)
        x, y, _, _ = cv2.boundingRect(np.vstack(contours))
        cv2.putText(img, str(int(label)), (x, max(y - 8, 30)), FONT, 1.2, (0, 0, 0), 6)
        cv2.putText(img, str(int(label)), (x, max(y - 8, 30)), FONT, 1.2, line, 3)
        found.append((int(label), int(mask.sum())))
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), BORDER[kind], 24)
    cv2.putText(img, f"{shot} {kind}", (30, 70), FONT, 1.6, (0, 0, 0), 8)
    cv2.putText(img, f"{shot} {kind}", (30, 70), FONT, 1.6, (255, 255, 255), 3)
    return img, found


def sheet(images: list[np.ndarray]) -> np.ndarray:
    """그림들을 줄여 COLS장씩 한 줄에 놓은 한 장."""
    h, w = images[0].shape[:2]
    thumb_h = round(h * THUMB_W / w)
    rows = -(-len(images) // COLS)
    out = np.full((rows * thumb_h, COLS * THUMB_W, 3), 255, np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, COLS)
        out[r * thumb_h : (r + 1) * thumb_h, c * THUMB_W : (c + 1) * THUMB_W] = cv2.resize(img, (THUMB_W, thumb_h), interpolation=cv2.INTER_AREA)
    return out


def area_lines(objects: list[tuple[str, str, int, int]], classes: dict[int, str]) -> list[str]:
    """클래스마다 물체 수와 넓이 한 줄, 그 뒤에 넓이가 많이 다른 물체 목록."""
    lines, odd = ["클래스\t학습용\t검증용\t넓이 중앙값 px\t가장 작은\t가장 큰"], []
    for number, name in sorted(classes.items()):
        mine = [(shot, kind, area) for shot, kind, label, area in objects if label == number]
        if not mine:
            lines.append(f"{number} {name}\t0\t0\t—\t—\t—")
            continue
        areas = [area for _, _, area in mine]
        middle = float(np.median(areas))
        counts = [sum(1 for _, kind, _ in mine if kind == k) for k in ("train", "val")]
        lines.append(f"{number} {name}\t{counts[0]}\t{counts[1]}\t{middle:.0f}\t{min(areas)}\t{max(areas)}")
        odd += [f"  {shot} {number} {name}  넓이 {area} px (중앙값의 {area / middle:.2f}배)" for shot, _, area in mine if abs(area / middle - 1) > AREA_GAP]
    lines.append(f"넓이가 같은 클래스 중앙값과 {AREA_GAP:.0%} 넘게 다른 물체: {len(odd)}개" + ("" if odd else " (없음)"))
    return lines + odd


def main() -> None:
    classes, split = load_classes(), load_split()
    kinds = {shot: kind for kind in ("train", "val", "buffer") for shot in split.get(kind, [])}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images, objects = [], []
    for shot in sorted(kinds):
        img, found = draw_photo(shot, kinds[shot])
        cv2.imwrite(str(OUT_DIR / f"{shot}.png"), img)
        images.append(img)
        objects += [(shot, kinds[shot], label, area) for label, area in found]
    cv2.imwrite(str(SHEET_PATH), sheet(images))
    print(f"학습용 {len(split['train'])}장, 검증용 {len(split['val'])}장, 완충 {len(split.get('buffer', []))}장, 물체 {len(objects)}개")
    print("\n".join(area_lines(objects, classes)))
    print(f"그림: {OUT_DIR.as_posix()}/ 폴더, 한 장으로 모은 그림 {SHEET_PATH.as_posix()} (초록 테두리 = 학습용, 파랑 = 검증용, 회색 = 완충)")


if __name__ == "__main__":
    main()
