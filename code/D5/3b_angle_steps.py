"""D5 실습 3 더 해 보기 — 장면 사진을 목표 물체 중심으로 30°씩 돌려 가며 모델을 돌리고, 목표 물체 각도가 돌린 만큼 바뀌는지 본다.

물체를 손으로 돌리는 대신 컬러와 depth를 컴퓨터로 같이 돌린다. 각도는 −90°~90°라 90°를 넘기면 180°를 빼고 더한 값으로 나온다.
차이 = (이번 각도 − 0° 각도) − 돌린 각도를 −90°~90°로 맞춘 것. 0에 가까우면 각도가 돌린 만큼 따라온 것이다.
실행: python 3b_angle_steps.py         (2_pick_target.py 빈칸 1, 2를 채우고 TARGET을 정한 뒤. captures의 장면)
연습: python 3b_angle_steps.py sample  (captures/sample의 연습 장면)
결과: 화면에 돌린 각도마다 표, angle_steps.csv(연습이면 captures/sample)
화면에서 시계 방향으로 돌린다(D2와 같이 +각도가 시계 방향). 돌리면 사진 모서리가 비어 depth가 없는 칸이 생긴다.
원통처럼 돌려도 모양이 같은 물체는 각도가 정해지지 않으므로 상자나 판을 목표로 한다.
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # python 3b_angle_steps.py sample이면 captures/sample
STEPS = range(0, 180, 30)  # 돌릴 각도(°)
OUT_PATH = pick.OUT_DIR / "angle_steps.csv"


def wrap(a: float) -> float:
    return (a + 90) % 180 - 90


def target_at(model, dev, color: np.ndarray, depth: np.ndarray, center: tuple[float, float] | None, deg: int) -> dict | None:
    """사진을 center 중심 시계 방향으로 deg° 돌린 뒤의 목표 물체. center가 None이면 돌리지 않고 2_pick_target.py처럼 점수가 가장 높은 TARGET 물체를,
    아니면 돌린 중심에서 가장 가까운 TARGET 물체를 고른다."""
    m = cv2.getRotationMatrix2D(center or (0.0, 0.0), -deg, 1.0)  # OpenCV는 + 가 반시계 방향
    h, w = depth.shape
    c = cv2.warpAffine(color, m, (w, h), flags=cv2.INTER_LINEAR)
    d = cv2.warpAffine(depth, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)  # depth는 이웃 값을 섞지 않는다
    masks, labels, scores = detect(model, c, dev)
    found = []
    for mask, label, score in zip(masks, labels, scores):
        o = pick.measure(mask, d)
        if o is not None and int(label) == pick.TARGET:
            o["score"] = float(score)
            found.append(o)
    if not found:
        return None
    if center is None:
        return max(found, key=lambda o: o["score"])
    return min(found, key=lambda o: (o["u"] - center[0]) ** 2 + (o["v"] - center[1]) ** 2)


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    dev = device()
    model, classes = load_model(dev)
    first = target_at(model, dev, color, depth, None, 0)
    if first is None:
        raise SystemExit(f"목표 물체(클래스 {pick.TARGET})가 장면에 없습니다.")
    center = (first["u"], first["v"])
    print(f"목표 물체 {classes[pick.TARGET]}  중심 u {center[0]:.1f} v {center[1]:.1f}")
    print("돌린 각도(°)  각도(°)  바뀐 만큼(°)  차이(°)   점수")
    rows = []
    for deg in STEPS:
        o = first if deg == 0 else target_at(model, dev, color, depth, center, deg)
        if o is None:
            rows.append([deg])
            print(f"{deg:11d}  목표 물체를 못 찾음")
            continue
        change = wrap(o["angle"] - first["angle"])
        rows.append([deg, round(o["angle"], 1), round(change, 1), round(wrap(change - deg), 1), round(o["score"], 2)])
        print(f"{deg:11d} {o['angle']:8.1f} {change:12.1f} {wrap(change - deg):8.1f} {o['score']:6.2f}")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["turn_deg", "angle_deg", "change_deg", "error_deg", "score"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
