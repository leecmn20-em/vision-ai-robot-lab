"""D5 실습 1 — 작업 영역(ROI) 밖에서 나온 검출을 목표 후보에서 뺀다.

ROI(Region of Interest)는 물체를 집을 수 있는 사진 속 사각형이다. 작업대 밖이나 사진 가장자리에 걸친 물체는 집지 않는다.
가장자리에 걸친 물체는 일부가 사진 밖이라 마스크가 잘리고, 잘린 마스크의 중심은 실제 물체 중심이 아니다.
판정: 안 = 마스크가 모두 ROI 안 / 걸침 = 중심은 ROI 안, 마스크 일부가 밖 / 밖 = 중심이 ROI 밖. 목표 후보는 「안」만 남긴다.
중심은 마스크 픽셀 위치의 평균(무게중심)이다. 2_pick_target.py의 (u, v)(회전 사각형 중심)와 몇 px 다를 수 있다.
실행: python 1d_roi.py          (빈칸 1개를 채운 뒤. t17_roi_inside.py와 같은 줄이다. captures의 장면)
연습: python 1d_roi.py sample   (captures/sample의 연습 장면. 가장자리 장면은 python 0_make_sample.py edge로 만든다)
결과: 화면에 물체마다 판정, roi_check.csv, captures/roi.png (연습이면 captures/sample). 초록 = 안, 주황 = 걸침, 빨강 = 밖, 흰 사각형 = ROI
ROI는 2_pick_target.py 맨 위 ROI_PX를 쓴다. None이면 여기서는 사진 둘레 EDGE_PX를 뺀 임시 사각형으로 판정만 보여 주고,
2_pick_target.py는 사진 전체에서 목표를 고른다. 우리 작업대에 맞추려면 scene_color.png를 그림판으로 열어
작업대 왼쪽 위, 오른쪽 아래 모서리의 픽셀 위치(그림판 왼쪽 아래 숫자)를 읽어 2_pick_target.py의 ROI_PX에 넣는다.
그러면 2_pick_target.py도 「안」이 아닌 물체를 목표 후보에서 뺀다.
"""

import csv
import importlib

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # 장면 경로(CAP)와 결과 폴더(OUT_DIR)를 같이 쓴다

EDGE_PX = 150  # 2_pick_target.py의 ROI_PX가 None일 때 사진 둘레에서 빼는 폭(px, 약 30 mm). 작업대와 상관없는 임시값이다
CSV_PATH = pick.OUT_DIR / "roi_check.csv"
PNG_PATH = pick.CAP / "roi.png"
COLORS = {"in": (0, 170, 0), "edge": (0, 140, 255), "out": (0, 0, 230)}  # BGR
NAMES = {"in": "안", "edge": "걸침", "out": "밖"}


def inside_roi(u: float, v: float, roi: tuple[int, int, int, int]) -> bool:
    """점 (u, v)가 ROI 사각형 안인가. 왼쪽·위 경계는 안, 오른쪽·아래 경계는 밖으로 센다."""
    u0, v0, u1, v1 = roi
    # TODO(빈칸): u가 u0 이상 u1 미만이고, v가 v0 이상 v1 미만이면 True인 식을 쓴다.
    # 사용법: 파이썬은 a <= x < b처럼 비교를 이어 쓸 수 있다. 두 조건은 and로 묶는다.
    return ____


def judge(mask: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[str, float, float, float]:
    """(판정, 중심 u, 중심 v, ROI 밖 픽셀 %)."""
    vs, us = np.nonzero(mask)
    u, v = float(us.mean()), float(vs.mean())
    u0, v0, u1, v1 = roi
    out_pct = 100 * float(np.mean((us < u0) | (us >= u1) | (vs < v0) | (vs >= v1)))  # 픽셀이 많아 배열로 한 번에 센다. 판정 기준은 inside_roi와 같다
    if not inside_roi(u, v, roi):
        return "out", u, v, out_pct
    return ("edge" if out_pct > 0 else "in"), u, v, out_pct


def main() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    if color is None:
        raise SystemExit(f"{pick.COLOR_PATH.as_posix()}이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    h, w = color.shape[:2]
    roi = pick.ROI_PX or (EDGE_PX, EDGE_PX, w - EDGE_PX, h - EDGE_PX)
    dev = device()
    model, _ = load_model(dev)
    masks, labels, scores = detect(model, color, dev)
    out = color.copy()
    cv2.rectangle(out, roi[:2], roi[2:], (255, 255, 255), 4)
    rows = []
    print(f"ROI (u0, v0, u1, v1) = {roi}  사진 {w} × {h} px")
    if pick.ROI_PX is None:
        print(f"2_pick_target.py의 ROI_PX가 None이라 임시 ROI(둘레 {EDGE_PX} px)로 판정만 보여 준다. 목표 고르기는 아직 사진 전체에서 한다")
    print(" #  클래스  점수   중심 u   중심 v  밖(%)  판정")
    for i, (mask, label, score) in enumerate(zip(masks, labels, scores)):
        kind, u, v, out_pct = judge(mask, roi)
        rows.append([i, int(label), round(float(score), 2), round(u, 1), round(v, 1), round(out_pct, 1), kind])
        print(f"{i:2d} {int(label):6d} {score:5.2f} {u:8.1f} {v:8.1f} {out_pct:6.1f}  {NAMES[kind]}")
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, COLORS[kind], 4)
        cv2.putText(out, f"#{i} {kind}", (round(u) + 10, round(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLORS[kind], 2)
    keep = [r for r in rows if r[-1] == "in"]
    print(f"목표 후보: {len(keep)}개 / 찾은 물체 {len(rows)}개 (걸침 {sum(r[-1] == 'edge' for r in rows)}, 밖 {sum(r[-1] == 'out' for r in rows)})")
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["no", "class", "score", "cu", "cv", "out_pct", "kind", "u0", "v0", "u1", "v1"])
        wr.writerows(r + list(roi) for r in rows)
    cv2.imwrite(str(PNG_PATH), out)
    print("저장:", CSV_PATH.as_posix(), PNG_PATH.as_posix())


if __name__ == "__main__":
    main()
