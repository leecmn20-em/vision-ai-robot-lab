"""D5 실습 1 — 장면 사진을 90°씩 돌려 모델에 넣고, 같은 물체를 같은 클래스·비슷한 점수로 찾는지 본다.

물체는 그대로 두고 사진만 컴퓨터로 돌린다. 학습 사진에 없던 방향에서 모델이 약하면 돌린 사진에서 물체를 놓치거나 클래스가 바뀐다.
돌린 사진에서 찾은 중심을 원래 사진 좌표로 되돌려, 원래(0°) 검출과 MATCH_PX 안에 있으면 같은 물체로 짝짓는다.
연습 장면은 그림자 띠가 물체 오른쪽(+u)에만 생기도록 만들었다. 돌리면 그림자 방향도 같이 돈다.
실행: python 1f_rotate.py          (빈칸 1개를 채운 뒤. t19_rotate_back.py와 같은 줄이다. captures의 장면)
연습: python 1f_rotate.py sample   (captures/sample의 연습 장면)
결과: 화면에 돌린 각도마다 찾은 수·짝·클래스 같음·점수 차, 짝이 없거나 클래스가 바뀐 물체 목록, rotate.csv (연습이면 captures/sample)
화면에서 시계 방향으로 돌린다(3b_angle_steps.py와 같은 방향). 90° 단위라 사진 모서리가 비지 않는다.
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # 장면 경로(CAP)와 결과 폴더(OUT_DIR)를 같이 쓴다

TURNS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
MATCH_PX = 20  # 되돌린 중심이 원래 중심에서 이 안이면 같은 물체로 본다(px, 약 4 mm)
CSV_PATH = pick.OUT_DIR / "rotate.csv"


def back(u2: float, v2: float, angle: int, w: int, h: int) -> tuple[float, float]:
    """돌린 사진의 점 (u2, v2)를 원래 사진(가로 w, 세로 h)의 점으로 되돌린다."""
    if angle == 90:  # 원래 (u, v)가 돌린 사진의 (h − 1 − v, u)로 간다
        # TODO(빈칸): 원래 v를 u2로 쓴다. 위 주석의 u2 = h − 1 − v를 v에 대해 푼다.
        # 사용법: u2 = h − 1 − v의 양쪽에 v를 더하고 u2를 빼면 v를 u2와 h로 쓴 식이 된다.
        return v2, ____
    if angle == 180:  # 원래 (u, v)가 (w − 1 − u, h − 1 − v)로 간다
        return w - 1 - u2, h - 1 - v2
    if angle == 270:  # 원래 (u, v)가 (v, w − 1 − u)로 간다
        return w - 1 - v2, u2
    return u2, v2


def centers(masks: np.ndarray) -> list[tuple[float, float]]:
    """마스크마다 픽셀 위치의 평균(무게중심)."""
    out = []
    for m in masks:
        vs, us = np.nonzero(m)
        out.append((float(us.mean()), float(vs.mean())))
    return out


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    h, w = color.shape[:2]
    dev = device()
    model, _ = load_model(dev)
    base_masks, base_labels, base_scores = detect(model, color, dev)
    base = list(zip(centers(base_masks), base_labels, base_scores))
    rows, notes = [], []
    print(f"0° 검출 {len(base)}개. 짝 = 되돌린 중심이 {MATCH_PX} px 안")
    print("각도  찾은 수  짝  클래스 같음  점수 차 평균  점수 차 최대  중심 차 최대(px)")
    for angle, code in TURNS.items():
        img = color if code is None else cv2.rotate(color, code)
        masks, labels, scores = detect(model, img, dev)
        found = [(back(u2, v2, angle, w, h), int(c), float(s)) for (u2, v2), c, s in zip(centers(masks), labels, scores)]
        pairs = []
        for k, ((u, v), c, s) in enumerate(base):
            near = min(found, key=lambda f: np.hypot(f[0][0] - u, f[0][1] - v), default=None)
            if near is None or np.hypot(near[0][0] - u, near[0][1] - v) > MATCH_PX:
                notes.append(f"{angle}°: #{k} (클래스 {int(c)}) 짝 없음")
                continue
            pairs.append((abs(near[2] - s), float(np.hypot(near[0][0] - u, near[0][1] - v)), near[1] == int(c)))
            if near[1] != int(c):
                notes.append(f"{angle}°: #{k} 클래스 {int(c)} → {near[1]}")
        same = sum(p[2] for p in pairs)
        ds = [p[0] for p in pairs] or [0.0]
        shift = max((p[1] for p in pairs), default=0.0)
        rows.append([angle, len(found), len(pairs), same, round(float(np.mean(ds)), 3), round(max(ds), 3), round(shift, 1)])
        print(f"{angle:4d} {len(found):8d} {len(pairs):3d} {same:11d} {np.mean(ds):13.3f} {max(ds):13.3f} {shift:16.1f}")
    for n in notes:
        print("  " + n)
    if not notes:
        print("  네 방향 모두 0°의 물체를 같은 클래스로 찾았다")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["angle", "found", "matched", "same_class", "score_diff_mean", "score_diff_max", "shift_max_px"])
        wr.writerows(rows)
    print("저장:", CSV_PATH.as_posix())


if __name__ == "__main__":
    main()
