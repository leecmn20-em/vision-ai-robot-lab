"""D5 실습 4 더 해 보기 — 목표 물체의 크기(긴 변, 짧은 변)를 사진에서 mm로 재고, 자로 잰 값과 비교한다.

크기(mm) = 마스크 사각형(minAreaRect)의 변 길이(px) × Z / fx (t12_size_mm.py와 같은 식). Z는 2_pick_target.py의 Z(윗면까지 거리)다.
마스크가 옆면까지 덮으면(사진 가운데에서 먼 물체) 사진에서 잰 크기가 자로 잰 값보다 커진다.
실행: python 4b_target_size.py               (2_pick_target.py를 채운 뒤. captures의 장면. target_size.json에 저장)
      python 4b_target_size.py 자 긴변 짧은변  (자로 잰 목표 물체 윗면 크기 mm를 target_size.json에 더하고 차이를 본다. 예: python 4b_target_size.py 자 40 25)
연습: 맨 앞에 sample (python 4b_target_size.py sample, python 4b_target_size.py sample 자 39 25). 연습 상자는 약 39 × 25 mm로 만들었다
필요: intrinsics.json (연습은 필요 없다. mm_tools.py 참고)
결과: 화면에 크기 표, target_size.json(연습이면 captures/sample)
"""

import importlib
import json
import math
import sys

import cv2

from detector import detect, device, load_model
from mm_tools import load_k

pick = importlib.import_module("2_pick_target")  # python 4b_target_size.py sample이면 captures/sample
OUT_PATH = pick.OUT_DIR / "target_size.json"


def measure_size() -> None:
    color = cv2.imread(str(pick.COLOR_PATH))
    depth = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
    if color is None or depth is None:
        raise SystemExit(f"{pick.CAP.as_posix()}에 장면이 없습니다. 1_capture_scene.py(연습은 0_make_sample.py)를 먼저 실행하세요.")
    k = load_k(pick.PRACTICE)
    dev = device()
    model, classes = load_model(dev)
    masks, labels, scores = detect(model, color, dev)
    objects = []
    for mask, label, score in zip(masks, labels, scores):
        o = pick.measure(mask, depth)
        if o is not None:
            o["label"], o["score"] = int(label), float(score)
            objects.append(o)
    t = pick.choose(objects)
    if t is None:
        raise SystemExit(f"목표 물체(클래스 {pick.TARGET})가 장면에 없습니다.")
    w, h = t["rect"][1]
    f = (k["fx"] + k["fy"]) / 2  # 사각형이 기울어 있으면 가로·세로가 섞이므로 두 초점거리의 평균을 쓴다
    long_px, short_px = max(w, h), min(w, h)
    result = {
        "name": classes[t["label"]],
        "z_mm": round(t["z"], 1),
        "from_center_px": round(math.hypot(t["u"] - k["cx"], t["v"] - k["cy"]), 1),
        "long_px": round(long_px, 1),
        "short_px": round(short_px, 1),
        "long_mm": round(long_px * t["z"] / f, 1),
        "short_mm": round(short_px * t["z"] / f, 1),
    }
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"목표 물체 {result['name']}  Z {result['z_mm']} mm  사진 가운데에서 {result['from_center_px']} px")
    print(f"긴 변 {result['long_px']} px = {result['long_mm']} mm,  짧은 변 {result['short_px']} px = {result['short_mm']} mm")
    print("저장:", OUT_PATH.as_posix(), " 자로 잰 뒤: python 4b_target_size.py " + ("sample " if pick.PRACTICE else "") + "자 긴변 짧은변")


def add_ruler(long_mm: float, short_mm: float) -> None:
    if not OUT_PATH.exists():
        raise SystemExit(f"{OUT_PATH.as_posix()}가 없습니다. python 4b_target_size.py를 먼저 실행하세요.")
    result = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    result.update(ruler_long_mm=long_mm, ruler_short_mm=short_mm,
                  diff_long_mm=round(result["long_mm"] - long_mm, 1), diff_short_mm=round(result["short_mm"] - short_mm, 1))
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("        사진(mm)  자(mm)  차이(mm)")
    print(f"긴 변   {result['long_mm']:8.1f} {long_mm:7.1f} {result['diff_long_mm']:+9.1f}")
    print(f"짧은 변 {result['short_mm']:8.1f} {short_mm:7.1f} {result['diff_short_mm']:+9.1f}")
    print("저장:", OUT_PATH.as_posix())


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "sample"]
    if not args:
        measure_size()
    elif len(args) == 3 and args[0] == "자":
        add_ruler(float(args[1]), float(args[2]))
    else:
        raise SystemExit("사용법: python 4b_target_size.py  |  python 4b_target_size.py 자 긴변 짧은변   (연습이면 python 4b_target_size.py sample 자 긴변 짧은변)")


if __name__ == "__main__":
    main()
