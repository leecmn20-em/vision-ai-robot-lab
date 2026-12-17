"""D7 실습 2 — 값을 일부러 틀리게 넣고, 이동 전 검사가 어디서 막는지(또는 못 막는지) 본다. 로봇에는 연결하지 않는다.

실행: python 3_fault_inject.py list   고장 6개의 설명만 출력한다. 통과할 것 같은 번호를 먼저 정해 둔다
      python 3_fault_inject.py        6개를 하나씩 넣어 2_move_path.py의 검사를 돌리고 결과를 보여 준다
필요: 2_move_path.py(빈칸을 채운 것), ../D6/base_target.json, ../D6/robot.json, place.json. ../D6/offset.json이 없으면 연습 값(dx −4.52, dy −0.64)으로 본다
결과: captures/fault_log.csv (고장 번호, 멈췄는가, 멈춘 경유점, 이유). 제출 파일이다
2_move_path.py의 apply_offset, choose_place, check_offset, check_spots, check_path를 그대로 부른다. 값 파일은 고치지 않는다.
"""

import csv
import importlib
import math
import re
import sys
from pathlib import Path

if not Path("2_move_path.py").exists():
    raise SystemExit("터미널이 code/D7 폴더가 아닙니다. cd code/D7로 옮긴 뒤 다시 실행하세요.")
sys.path.insert(0, ".")
move_path = importlib.import_module("2_move_path")  # 파일 이름이 숫자로 시작해 import 문으로는 못 가져온다
robot_io = move_path.robot_io

LOG_PATH = Path("captures") / "fault_log.csv"
FALLBACK_OFFSET = {"dx_mm": -4.52, "dy_mm": -0.64, "n": 5, "practice": True}
FAULTS = [
    ("F0", "고장 없음 (기준)"),
    ("F1", "놓을 곳 윗면 Z를 줄자로 잘못 읽어 5 mm로 적었다"),
    ("F2", "D6 보정 dx_mm를 mm가 아니라 0.001 mm 단위로 적었다 (−4.52 → −4520)"),
    ("F3", "D6 보정 부호를 반대로 적었다 (dx, dy에 마이너스 대신 플러스)"),
    ("F4", "놓을 곳 클래스 이름을 틀리게 적었다 (공통 놓을 곳에서 가장 먼 클래스 이름의 마지막 글자 빠짐)"),
    ("F5", "물체를 놓을 곳 바로 옆에 둔 채로 D5, D6을 다시 하지 않았다"),
    ("F6", "물체 윗면 Z를 m 단위로 적었다 (22.3 mm → 0.0223)"),
]


def load_inputs() -> tuple[dict, dict, dict, object]:
    target = move_path.read_json(move_path.BASE_PATH, "D6 2_to_base.py(연습이면 2_to_base.py sample)를 먼저 실행하세요.")
    place = move_path.read_json(move_path.PLACE_PATH, "0_make_sample.py나 1_save_place.py를 먼저 실행하세요.")
    offset = move_path.read_json(move_path.OFFSET_PATH, "") if move_path.OFFSET_PATH.exists() else FALLBACK_OFFSET
    return target, place, offset, robot_io.load_limits(move_path.ROBOT_PATH)


def run_check(limits, target: dict, place_all: dict, offset: dict | None, name: str) -> tuple[bool, str, str]:
    """2_move_path.py의 이동 전 검사를 그대로 돌린다. (멈췄는가, 멈춘 경유점 번호나 「이동 전」, 이유)."""
    try:
        if offset is not None:
            move_path.check_offset(offset)
        place = move_path.choose_place(place_all, name)
        move_path.check_spots(False, target, place, ())
        path = move_path.make_path(move_path.apply_offset(target, offset), place, limits.tool_rotation_deg)
        move_path.check_path(path, limits)
    except robot_io.SafetyError as e:
        found = re.match(r"경유점 (\d)", str(e))
        return True, found.group(1) if found else "?", str(e)
    except SystemExit as e:
        return True, "이동 전", str(e)
    return False, "", ""


def far_class(place: dict) -> str | None:
    """공통 놓을 곳에서 가장 먼 클래스 이름. by_class가 없으면 None. 이름을 틀렸을 때 경로가 가장 크게 바뀌는 클래스다."""
    by_class = place.get("by_class") or {}
    return max(by_class, key=lambda k: math.hypot(by_class[k]["x_mm"] - place["x_mm"], by_class[k]["y_mm"] - place["y_mm"]), default=None)


def inject(fault: str, target: dict, place: dict, offset: dict, name: str) -> tuple[dict, dict, dict | None, str]:
    """고장 하나를 넣은 (target, place, offset, name)을 돌려준다. 원본은 바꾸지 않는다."""
    target, place = dict(target), dict(place)
    if fault == "F1":
        place["z_mm"] = 5.0
        place["by_class"] = {k: {**v, "z_mm": 5.0} for k, v in (place.get("by_class") or {}).items()}
    elif fault == "F2":
        offset = {**offset, "dx_mm": offset["dx_mm"] * 1000}
    elif fault == "F3":
        offset = {**offset, "dx_mm": -offset["dx_mm"], "dy_mm": -offset["dy_mm"]}
    elif fault == "F4":
        name = (far_class(place) or name)[:-1] or name + "x"
    elif fault == "F5":
        place = {**place, "x_mm": target["x_mm"] + 10.0, "y_mm": target["y_mm"], "by_class": {}}
    elif fault == "F6":
        target["z_mm"] = target["z_mm"] / 1000.0
    return target, place, offset, name


def note_for(fault: str, offset: dict, place: dict, name: str) -> str:
    """검사를 통과한 고장이 실제로 무엇을 망치는지 한 줄로 설명한다."""
    if fault == "F3":
        return f"검사 통과. 보정이 맞았다면 0이던 어긋남이 {2 * math.hypot(offset['dx_mm'], offset['dy_mm']):.1f} mm로 커진다(자로만 알 수 있다)"
    if fault == "F4":
        by_class = place.get("by_class") or {}
        if not by_class:
            return "검사 통과. place.json에 by_class가 없어 원래도 공통 놓을 곳이다(1_save_place.py class로 클래스 자리를 저장해야 차이가 난다)"
        right = next((k for k in by_class if k[:-1] == name), None)
        if right is None:
            return "검사 통과. 이름이 by_class에 없어 공통 놓을 곳으로 간다(경고 줄만 나온다)"
        spot = by_class[right]
        moved = math.hypot(spot["x_mm"] - place["x_mm"], spot["y_mm"] - place["y_mm"])
        if moved < 1.0:
            return f"검사 통과. 「{right}」 자리가 공통 놓을 곳과 같아 경로는 그대로다(실습실에서는 클래스마다 다른 자리를 저장한다)"
        return (
            f"검사 통과. 「{name}」이 by_class에 없어 4~6번이 「{right}」 자리(X {spot['x_mm']:.1f}, Y {spot['y_mm']:.1f})에서 "
            f"공통 놓을 곳(X {place['x_mm']:.1f}, Y {place['y_mm']:.1f})으로 {moved:.0f} mm 옮겨 간다(경고 줄만 나온다)"
        )
    return "검사 통과"


def main() -> None:
    if sys.argv[1:] not in ([], ["list"]):
        raise SystemExit("인자는 없거나 list 하나다. python 3_fault_inject.py list 또는 python 3_fault_inject.py")
    if sys.argv[1:] == ["list"]:
        for fault, text in FAULTS:
            print(f"{fault}  {text}")
        print("통과할 것 같은 고장 번호를 먼저 정한 뒤 python 3_fault_inject.py를 실행하세요.")
        return
    target, place_all, offset, limits = load_inputs()
    name = target["name"]
    LOG_PATH.parent.mkdir(exist_ok=True)
    rows = []
    for fault, text in FAULTS:
        t, p, o, n = inject(fault, target, place_all, offset, name)
        stopped, where, reason = run_check(limits, t, p, o, n)
        result = reason if stopped else note_for(fault, o, p, n)
        print(f"{fault}  {text}\n    → {'멈춤 (' + (where if where == '이동 전' else '경유점 ' + where) + ')' if stopped else '통과'}: {result}")
        rows.append([fault, "1" if stopped else "0", where, result])
    with LOG_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fault", "stopped", "stop_at", "reason"])
        writer.writerows(rows)
    passed = [r[0] for r in rows[1:] if r[1] == "0"]
    print(f"저장: {LOG_PATH.as_posix()}  이동 전 검사를 통과한 고장: {', '.join(passed) if passed else '없음'}")
    if passed:
        print("통과한 고장은 로봇이 그대로 움직인다. 이런 고장은 줄자와 눈으로만 알 수 있다.")


if __name__ == "__main__":
    main()
