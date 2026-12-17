"""D5 실습 1 더 해 보기 — 마스크 경계가 몇 px 흔들리면 물체 중심(u, v)과 각도가 얼마나 바뀌는지 본다.

모델 마스크는 경계가 몇 px씩 틀린다. 마스크를 GROWS px만큼 깎거나(−) 불려서(+) 2_pick_target.py와 같은 방법(가장 큰 조각의 회전 사각형)으로
중심과 각도를 다시 구하고, 원래 마스크의 값과 비교한다. 마스크를 고르게 깎으면 중심은 거의 그대로이고, 한쪽만 틀리면 중심이 밀린다.
한쪽만 틀린 경우는 마스크 오른쪽(+u)만 깎은 줄(오른쪽)로 본다. 연습 장면의 그림자 띠가 물체 오른쪽에 생기는 것과 같은 방향이다.
Z는 2b_z_methods.py에서 본다.
실행: python 1h_mask_edge.py          (captures의 장면. 빈칸 없음)
연습: python 1h_mask_edge.py sample   (captures/sample의 연습 장면)
결과: 화면에 물체마다 중심 차(px)와 각도 차(°)의 최대, mask_edge.csv (연습이면 captures/sample)
mm는 MM_PER_PX(Z 약 360 mm에서 1 px ≈ 0.2 mm)로 어림한다. 정확한 값은 t09_px_to_mm.py 방법으로 구한다.
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # 장면 경로, long_side_angle(D2·D3와 같은 각도 기준)을 같이 쓴다

GROWS = (-8, -4, -2, 2, 4, 8)  # 깎고(−) 불리는(+) 폭(px)
SIDE_PX = 8  # 오른쪽만 깎는 폭(px)
MM_PER_PX = 0.2  # 어림값. fx 1811.6, Z 362 mm면 1 px = 362 ÷ 1811.6 ≈ 0.2 mm
CSV_PATH = pick.OUT_DIR / "mask_edge.csv"


def rect_of(mask: np.ndarray) -> tuple[float, float, float] | None:
    """가장 큰 조각의 회전 사각형 (u, v, 각도). 2_pick_target.py measure()와 같은 방법."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    (u, v), (w, h), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    return u, v, pick.long_side_angle(w, h, angle)


def angle_diff(a: float, b: float) -> float:
    """−90°~90°로 맞춘 각도 차(t04_angle_diff.py와 같은 규칙)."""
    return (a - b + 90) % 180 - 90


def changed(mask: np.ndarray) -> list[np.ndarray]:
    """GROWS마다 깎거나 불린 마스크, 끝에 오른쪽만 깎은 마스크."""
    m = mask.astype(np.uint8)
    out = []
    for g in GROWS:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(g) + 1, 2 * abs(g) + 1))
        out.append(cv2.dilate(m, k) if g > 0 else cv2.erode(m, k))
    shifted = np.zeros_like(m)
    shifted[:, :-SIDE_PX] = m[:, SIDE_PX:]  # 왼쪽으로 SIDE_PX 민 마스크와 겹친 곳 = 오른쪽 끝 SIDE_PX만 깎은 마스크
    out.append(m & shifted)
    return out


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    dev = device()
    model, _ = load_model(dev)
    masks, labels, _ = detect(model, color, dev)
    print(f"깎고 불린 폭 {GROWS} px, 오른쪽만 {SIDE_PX} px. 1 px ≈ {MM_PER_PX} mm로 어림")
    print(" #  클래스  고르게: 중심 차 최대(px)  각도 차 최대(°)   오른쪽만: 중심 차(px)  (mm)  각도 차(°)")
    rows = []
    for i, (mask, label) in enumerate(zip(masks, labels)):
        base = rect_of(mask)
        if base is None:
            continue
        rects = [rect_of(m) for m in changed(mask)]
        even = [r for r in rects[:-1] if r is not None]
        side = rects[-1]
        shift = max(np.hypot(r[0] - base[0], r[1] - base[1]) for r in even)
        turn = max(abs(angle_diff(r[2], base[2])) for r in even)
        s_shift = float(np.hypot(side[0] - base[0], side[1] - base[1])) if side else float("nan")
        s_turn = abs(angle_diff(side[2], base[2])) if side else float("nan")
        rows.append([i, int(label), round(shift, 1), round(turn, 1), round(s_shift, 1), round(s_turn, 1)])
        print(f"{i:2d} {int(label):6d} {shift:22.1f} {turn:16.1f} {s_shift:22.1f} {s_shift * MM_PER_PX:5.1f} {s_turn:10.1f}")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["no", "class", "even_shift_px", "even_turn_deg", "side_shift_px", "side_turn_deg"])
        wr.writerows(rows)
    print("원통은 긴 변이 없어 각도 차가 크게 나와도 오차로 세지 않는다(설명 4).")
    print("저장:", CSV_PATH.as_posix())


if __name__ == "__main__":
    main()
