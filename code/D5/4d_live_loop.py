"""D5 실습 4 더 해 보기 — 찍기, 검출, 목표 고르기를 프레임마다 반복하며 한 바퀴가 몇 초 걸리는지와 목표 물체가 프레임 사이에 바뀌는지 본다. 로봇은 움직이지 않는다.

D8 전체 흐름에서 1단계가 한 번 도는 시간이 이 값이다. 목표가 프레임마다 다르게 나오면 그 값으로 로봇을 움직일 수 없으므로, 같은 장면에서 값이 얼마나 흔들리는지 알아 둔다.
실행: python 4d_live_loop.py          (물체를 놓은 그대로 10프레임. 카메라로 찍는다. 도는 중에 물체를 손으로 옮겨 보면 값이 바뀌는 것을 본다)
      python 4d_live_loop.py 20       (프레임 수를 20으로)
연습: python 4d_live_loop.py sample   (카메라 없이. 연습 장면을 차례로 만들어 쓴다. 끝에 프레임 수를 붙여도 된다)
멈추기: Windows에서 q 키를 누르면 그 프레임까지 하고 끝낸다 (Ctrl+C도 된다)
결과: 화면에 프레임마다 시간(초)과 목표 변화, live_loop.csv (연습이면 captures/sample). target.json은 만들지 않는다
- 찍기: 카메라 촬영 시간. 연습에서는 카메라가 없으므로 연습 장면을 컴퓨터로 만드는 시간이라 실제 촬영 시간이 아니다
- 검출: 모델로 물체를 찾고 물체마다 (u, v, Z, 각도)를 구하는 시간. 첫 프레임은 GPU 준비 때문에 더 걸릴 수 있다
- 고르기: choose()로 목표 물체를 고르는 시간
- 변화: 이전 프레임과 목표의 클래스가 다르거나 (u, v)가 JUMP_PX 넘게 움직이면 「이동」, 목표가 사라지거나 생기면 「없어짐」·「생김」
- 연습 장면 순서(SEQ): 같은 장면은 사진이 완전히 같아 값도 같다. 실제 카메라의 흔들림은 8_repeat_std.py로 잰다
"""

import csv
import importlib
import importlib.util
import sys
import time

import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # python 4d_live_loop.py sample이면 captures/sample
JUMP_PX = 5.0  # 목표 위치가 이만큼(px, 약 1 mm) 넘게 움직이면 이동으로 본다
SEQ = [(0, None), (0, None), (1, None), (1, None), (20, "touch"), (21, "edge")]  # 연습 장면: (시드, 변형). 0_make_sample.py의 0, 1, touch, edge 장면과 같다
OUT_PATH = pick.OUT_DIR / "live_loop.csv"
FIELDS = ["frame", "capture_s", "detect_s", "choose_s", "total_s", "found", "class", "u", "v", "z_mm", "change"]


def quit_pressed() -> bool:
    """Windows에서 q 키가 눌렸는지. 다른 운영체제는 Ctrl+C로 멈춘다."""
    try:
        import msvcrt
    except ImportError:
        return False
    return msvcrt.kbhit() and msvcrt.getwch().lower() == "q"


def practice_source():
    """연습: 프레임마다 연습 장면 하나를 만들어 (컬러, depth)를 돌려주는 함수."""
    # import_module로는 sys.path 앞에 있는 ../D3의 같은 이름 파일이 읽힌다
    spec = importlib.util.spec_from_file_location("d5_sample", "0_make_sample.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    state = {"i": 0}

    def grab():
        seed, variant = SEQ[state["i"] % len(SEQ)]
        state["i"] += 1
        _, color, depth = make.make_scene(seed, variant=variant)
        return color, depth

    return grab, lambda: None


def camera_source():
    """실제: 카메라에 한 번 연결하고 프레임마다 찍는 함수와 연결을 닫는 함수."""
    cap = importlib.import_module("1_capture_scene")  # mecheye는 카메라로 찍을 때만 필요하다
    camera = cap.Camera()
    if not cap.find_and_connect(camera):
        raise SystemExit("카메라에 연결하지 못했습니다.")

    def grab():
        shot = cap.capture(camera)
        if shot is None:
            raise SystemExit("촬영에 실패했습니다.")
        return shot

    return grab, camera.disconnect


def find_objects(color: np.ndarray, depth: np.ndarray, model, dev) -> list[dict]:
    """2_pick_target.py main()과 같은 순서로 물체 표를 만든다."""
    objects = []
    for mask, label, score in zip(*detect(model, color, dev)):
        o = pick.measure(mask, depth)
        if o is not None:
            o["label"], o["score"] = int(label), float(score)
            objects.append(o)
    return objects


def change(prev: dict | None, cur: dict | None, first: bool) -> str:
    if first:
        return "처음"
    if prev is None or cur is None:
        return "같음(둘 다 없음)" if prev is cur else ("생김" if prev is None else "없어짐")
    moved = np.hypot(cur["u"] - prev["u"], cur["v"] - prev["v"])
    return "이동" if cur["label"] != prev["label"] or moved > JUMP_PX else "같음"


def frame_args() -> int:
    """명령 끝의 정수가 프레임 수다. 없으면 10."""
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    return int(nums[0]) if nums else 10


def main() -> None:
    n = frame_args()
    dev = device()
    model, _ = load_model(dev)
    grab, close = practice_source() if pick.PRACTICE else camera_source()
    rows, prev, i = [], None, 0
    print("프레임  찍기  검출  고르기   합계(초)  물체  목표(클래스, u, v)         변화")
    try:
        while i < n and not quit_pressed():
            t0 = time.perf_counter()
            color, depth = grab()
            t1 = time.perf_counter()
            objects = find_objects(color, depth, model, dev)
            t2 = time.perf_counter()
            target = pick.choose(objects)
            t3 = time.perf_counter()
            what = change(prev, target, i == 0)
            pos = f"{target['label']}, {target['u']:6.1f}, {target['v']:6.1f}" if target else "없음"
            print(f"{i + 1:5d} {t1 - t0:6.2f} {t2 - t1:5.2f} {t3 - t2:6.3f} {t3 - t0:9.2f} {len(objects):5d}  {pos:26s} {what}")
            rows.append([i + 1, f"{t1 - t0:.3f}", f"{t2 - t1:.3f}", f"{t3 - t2:.4f}", f"{t3 - t0:.3f}", len(objects)] + ([target["label"], round(target["u"], 1), round(target["v"], 1), round(target["z"], 1)] if target else ["", "", "", ""]) + [what])
            prev, i = target, i + 1
    except KeyboardInterrupt:
        print("Ctrl+C로 멈춤")
    finally:
        close()
    if not rows:
        return
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    total = [float(r[4]) for r in rows]
    jumps = sum(r[-1] in ("이동", "없어짐", "생김") for r in rows)
    print(f"{len(rows)}프레임: 한 바퀴 평균 {np.mean(total):.2f}초 (가장 느린 {max(total):.2f}초), 목표가 바뀐 프레임 {jumps}개")
    print("저장:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
