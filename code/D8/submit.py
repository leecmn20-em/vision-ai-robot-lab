"""D8 제출 확인 — 오늘 낼 파일이 있는지 보고, 파일에서 읽은 값을 보여 준다.

실행: python submit.py
- D8에는 직접 잰 값을 넣는 변수가 없다. 모든 값은 스크립트가 run_log.csv와 captures 폴더에 저장한 파일에서 읽는다. 스톱워치로 잰 DO 켜진 시간은 python 4_do_timing.py 로 파일에 넣는다.
- 카메라도 로봇도 쓰지 않는다. 노트북 종류(실행 노트북 / 연습 노트북)는 ../D7/place.json의 practice 값으로 정하고, 그 노트북에서 하는 실습만 본다.
- 실습마다 항목이 「통과」인지 본다. 마지막 줄이 「모두 통과」면 강사에게 보여 준다.
"""

import csv
import json
import math
import re
from pathlib import Path

CAP = Path("captures")
RUN_LOG = Path("run_log.csv")
PICK_LOG = CAP / "pick_place_log.csv"
PLACE_PATH = Path("../D7/place.json")
OFFSET_PATH = Path("../D6/offset.json")
TARGET_FILE = Path("../D5/2_pick_target.py")
STAGES = ("촬영", "검출", "좌표변환", "모션+DO")
PRACTICE4_START = "15:00"  # 시간표의 실습 4 시작 시각. 실습실 줄을 실습 3 / 실습 5로 나누는 데만 쓴다
PRACTICE5_START = "16:05"  # 시간표가 바뀌면 이 두 값을 고친다 (2_run_all.py 맨 위 값과 같다)
CLASS_B = "원통"  # 3_sort_spots.py의 두 번째 클래스 이름
SAME_SPOT_CHECK_MM = 60  # 실습 4 실물 측정: 놓을 곳과 이만큼 떨어진 물체는 완주한다
missing = []


def check(label, ok, detail="", fail="없음", passed="통과", how=""):
    """항목 하나를 출력하고, 통과가 아니면 남은 항목에 넣는다. 통과가 아니고 how가 있으면 detail 대신 how(다음에 할 일)를 보인다."""
    shown = detail if ok or not how else how
    print(f"  {passed if ok else fail}  {label}{'  ' + shown if shown else ''}")
    if not ok:
        missing.append(label)


def read_csv(path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_text(path):
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def num(value):
    """숫자로 읽히면 float, 아니면 None."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def in_range(value, low, high):
    n = num(value)
    return n is not None and low <= n <= high


def const_of(path, name):
    """스크립트 맨 위 `NAME = 숫자` 줄의 숫자. 못 찾으면 None."""
    found = re.search(rf"^{name}\s*=\s*(-?\d+(?:\.\d+)?)", read_text(path), re.MULTILINE)
    return float(found.group(1)) if found else None


def at(row, key):
    return num(row.get(key))


def hhmm(row, key):
    return (row.get(key) or "")[11:16]


def image_exists(stem):
    return any(Path(f"{stem}{ext}").exists() for ext in (".jpg", ".jpeg", ".png"))


def times_ok(rows):
    return all(in_range(r.get(f"{s}_s"), 0, 600) for r in rows for s in STAGES)


def averages(rows):
    return [sum(float(r[f"{s}_s"]) for r in rows) / len(rows) for s in STAGES]


def spots_of(place):
    """place.json의 by_class에서 x_mm, y_mm가 숫자인 자리 이름 목록."""
    by_class = place.get("by_class")
    if not isinstance(by_class, dict):
        return []
    return [name for name, s in by_class.items() if isinstance(s, dict) and num(s.get("x_mm")) is not None and num(s.get("y_mm")) is not None]


def is_real_notebook(place):
    return place.get("practice") is False


def split_pick(pick):
    done = [r for r in pick if r.get("completed") == "true"]
    return [r for r in done if r.get("mode") == "practice"], [r for r in done if r.get("mode") == "real"]


def lab1(practice):
    print("실습 1. 연습 그리퍼로 실행하고 DO 줄 자리 찾기")
    check("captures/pick_place_log.csv의 연습 완주 줄", bool(practice), "" if practice else "python 1_pick_place.py (인자 없이 연습)를 실행한다. 실습실(real) 줄은 세지 않는다")
    base = [r for r in practice if at(r, "do_on_waypoint") == 2 and at(r, "do_off_waypoint") == 5 and r.get("wait_ok") == "true"]
    detail = f"2번 Z {at(base[0], 'grip_z_mm')} mm, DO 켜져 있을 예상 {at(base[0], 'expected_do_on_s')} s" if base else "DO 켬 2번·끔 5번, wait_ok true인 연습 줄이 없다. GRIP_AT = 2, RELEASE_AT = 5, GRIP_WAIT_S = 0.5 그대로 python 1_pick_place.py를 실행한다"
    check("DO를 2번에서 켜고 5번에서 끈 연습 줄", bool(base), detail)
    lab1_offset(practice)
    check("GRIP_AT = 1로 실행한 줄 (do_on_waypoint 1)", any(at(r, "do_on_waypoint") == 1 for r in practice), how="1_pick_place.py 맨 위 GRIP_AT를 1로 바꿔 python 1_pick_place.py를 실행한다. 끝나면 2로 되돌린다")
    slow = [r for r in practice if r.get("wait_ok") == "false" and at(r, "grip_wait_s") == 0.2]
    check("GRIP_WAIT_S = 0.2로 실행한 줄 (wait_ok false)", bool(slow), how="gripper_io.py 맨 위 GRIP_WAIT_S를 0.2로 바꿔 python 1_pick_place.py를 실행한다. 끝나면 0.5로 되돌린다")
    lab1_restored()


def lab1_offset(practice):
    """첫 연습 완주 줄에서 보정 후 − 보정 전이 offset_dx_mm와 같은지 본다."""
    if not practice:
        check("오프셋: 보정 후 X − 보정 전 X = offset_dx_mm (첫 연습 완주 줄)", False, "연습 완주 줄이 먼저 필요하다. python 1_pick_place.py를 실행한다")
        return
    r = practice[0]
    raw, obj, dx = at(r, "raw_x_mm"), at(r, "object_x_mm"), at(r, "offset_dx_mm")
    ok = None not in (raw, obj, dx) and abs(obj - raw - dx) <= 0.01
    detail = f"보정 전 X {raw} → 보정 후 X {obj}, offset_dx_mm {dx}" if ok else "raw_x_mm, offset_dx_mm 열이 없거나 값이 어긋난다. 옛 1_pick_place.py로 만든 줄이면 python 1_pick_place.py를 다시 실행한다"
    check("오프셋: 보정 후 X − 보정 전 X = offset_dx_mm (첫 연습 완주 줄)", ok, detail, fail="범위 밖")


def lab1_restored():
    grip, release = const_of(Path("1_pick_place.py"), "GRIP_AT"), const_of(Path("1_pick_place.py"), "RELEASE_AT")
    wait = const_of(Path("gripper_io.py"), "GRIP_WAIT_S")
    ok = grip == 2 and release == 5 and wait is not None and wait != 0.2
    check("되돌림: GRIP_AT = 2, RELEASE_AT = 5, GRIP_WAIT_S가 0.2가 아님", ok, f"지금 GRIP_AT {grip:g}, RELEASE_AT {release:g}, GRIP_WAIT_S {wait:g}" if None not in (grip, release, wait) else "1_pick_place.py나 gripper_io.py 맨 위 값을 읽지 못했다. 파일이 code/D8에 있는지 본다", fail="범위 밖")


def lab2(log, practice, place):
    print("실습 2. 연습 장면 5개 통합 실행")
    last = {r.get("장면"): r for r in log if r.get("모드") == "연습" and r.get("결과") == "완주"}
    rows = [last[s] for s in "01234" if s in last]
    lack = [s for s in "01234" if s not in last]
    detail = f"없는 장면: {', '.join(lack)}. python 2_run_all.py {lack[0]}처럼 장면 번호를 붙여 실행한다. 실습실(real) 줄은 세지 않는다" if lack else ""
    check("run_log.csv에 연습 장면 0~4 완주 줄 5개", not lack, detail)
    ok = not lack and times_ok(rows)
    if ok:
        avg = averages(rows)
        detail = "5장면 평균: " + " / ".join(f"{s} {a:.1f}" for s, a in zip(STAGES, avg)) + f" s. 가장 오래 걸린 단계: {STAGES[avg.index(max(avg))]}"
    else:
        detail = "장면 0~4 완주 줄이 먼저 필요하다" if lack else "단계별 시간 칸에 숫자가 아닌 값이 있다. run_log.csv를 열어 보고 그 장면을 다시 실행한다"
    check("단계별 시간이 숫자 (0~600 s)", ok, detail, fail="없음" if lack else "범위 밖")
    spots = spots_of(place)
    check("../D7/place.json에 by_class 두 자리", len(spots) >= 2, f"by_class: {', '.join(spots)}" if len(spots) >= 2 else "python 3_sort_spots.py를 실행한다 (빈칸 2곳을 먼저 채운다)")
    lab2_sort(practice, spots)


def lab2_sort(practice, spots):
    named = sorted({r.get("place_spot") for r in practice if r.get("place_spot") not in (None, "", "single")})
    ask = "3_sort_spots.py 뒤 D5 2_pick_target.py의 TARGET을 상자·원통 번호로 바꿔 python 2_run_all.py 0을 각각 실행한다"
    check("분류: 서로 다른 클래스 자리로 간 연습 완주 줄 2개", len(named) >= 2, f"place_spot: {', '.join(named)}" if len(named) >= 2 else ask)
    outside = [r for r in practice if r.get("place_spot") == "single" and r.get("object_name") not in (None, "") and r.get("object_name") not in spots]
    detail = f"{outside[-1].get('object_name')} → 단일 자리" if outside else "TARGET을 판 번호로 바꿔 python 2_run_all.py 0을 실행한다. by_class에 없는 클래스가 단일 자리로 간 줄이 필요하다"
    check("분류: by_class에 없는 클래스가 단일 자리로 간 연습 완주 줄", bool(outside), detail)


def lab3(log, real, place):
    print("실습 3. 강사와 함께 실습실 장비로 3회 완주")
    runs = [r for r in log if r.get("모드") == "실습실" and r.get("결과") == "완주" and hhmm(r, "시각") < PRACTICE4_START]
    detail = "" if len(runs) >= 3 else f"연습 줄은 세지 않는다. 강사와 함께 python 2_run_all.py real을 실행한다. 지금 {len(runs)}회"
    check("run_log.csv에 실습실 완주 3회 이상", len(runs) >= 3, detail)
    first = [r for r in real if hhmm(r, "time") < PRACTICE4_START]
    check("pick_place_log.csv에 실습실 완주 줄 3개 이상", len(first) >= 3, "" if len(first) >= 3 else f"연습 줄은 세지 않는다. python 2_run_all.py real로 실습실 실행을 한다. 지금 {len(first)}개")
    lab3_do(first)
    for n in (1, 2, 3):
        check(f"captures/io_screen_{n}.jpg (I/O 화면에서 DO가 켜진 사진, png도 가능)", image_exists(CAP / f"io_screen_{n}"), how="펜던트 I/O 화면에서 DO가 켜졌을 때 사진을 찍어 이 이름으로 저장한다")
    lab3_timing()
    lab3_sort(real, place)


def lab3_do(first):
    three = first[:3]
    ok = len(three) == 3 and all(at(r, "do_on_waypoint") == 2 and at(r, "do_off_waypoint") == 5 for r in three)
    got = ", ".join(f"켬 {r.get('do_on_waypoint')}번 끔 {r.get('do_off_waypoint')}번" for r in three)
    check("처음 3회 모두 DO를 2번에서 켜고 5번에서 끔", ok, got if three else "실습실 완주 줄이 먼저 필요하다", fail="범위 밖" if three else "없음")


def lab3_timing():
    rows = read_csv(CAP / "do_timing.csv")
    ok = len(rows) >= 3 and all(in_range(r.get("measured_s"), 0.01, 120) for r in rows)
    if ok:
        ratios = [float(r["ratio"]) for r in rows if num(r.get("ratio")) is not None]
        detail = f"{len(rows)}회" + (f", 손÷예상 평균 {sum(ratios) / len(ratios):.3f}" if ratios else "")
    else:
        detail = "회마다 스톱워치로 잰 시간(s)을 실습실 완주 순서대로 python 4_do_timing.py 35.6 35.2 35.5 처럼 넣는다 (숫자는 예시)" if len(rows) < 3 else "measured_s에 숫자가 아닌 값이 있다. python 4_do_timing.py를 다시 실행한다"
    check("captures/do_timing.csv에 손으로 잰 DO 켜진 시간 3회 이상", ok, detail, fail="없음" if len(rows) < 3 else "범위 밖")


def lab3_sort(real, place):
    spots = spots_of(place)
    check("../D7/place.json에 by_class 두 자리 (실습실 값)", len(spots) >= 2, f"by_class: {', '.join(spots)}" if len(spots) >= 2 else "실습실 노트북에서 python 3_sort_spots.py를 실행한다. 강사가 두 번째 자리가 비어 있는지 본다")
    named = [r for r in real if r.get("place_spot") == CLASS_B]
    detail = f"place_spot {named[-1].get('place_spot')}" if named else f"D5 TARGET을 {CLASS_B} 번호로 바꿔 python 2_run_all.py real을 실행한다. 연습 줄은 세지 않는다. 끝나면 TARGET을 되돌린다"
    check(f"분류 미션: {CLASS_B} 자리로 간 실습실 완주 줄", bool(named), detail)


def stage_stops(log, mode, stage):
    return [r for r in log if r.get("모드") == mode and (r.get("결과") or "").startswith(stage)]


def lab4(log, practice):
    print("실습 4. 일부러 망가뜨리고 멈춘 단계 찾기")
    ask = {"2단계": "D5 2_pick_target.py의 TARGET = 9로 바꿔 python 2_run_all.py를 실행한다", "3단계": "D6 T_base_cam.json 이름을 바꿔 python 2_run_all.py를 실행한다", "4단계": "D7 place.json의 y_mm = -400으로 바꿔 python 2_run_all.py를 실행한다"}
    for stage, how in ask.items():
        check(f"run_log.csv에 연습 {stage} 멈춤 줄", bool(stage_stops(log, "연습", stage)), how=f"{how}. 실습실(real) 줄은 세지 않는다. 끝나면 되돌린다")
    same = [r for r in stage_stops(log, "연습", "4단계") if "같은 자리" in (r.get("멈춘 이유") or "")]
    check("run_log.csv에 「같은 자리」로 멈춘 줄 (거리 30 mm)", bool(same), how="place.json x_mm를 물체 X − 30, y_mm를 물체 Y로 바꿔 python 2_run_all.py n을 실행한다")
    near = [r for r in practice if None not in (at(r, "object_x_mm"), at(r, "place_x_mm")) and abs(math.dist((at(r, "object_x_mm"), at(r, "object_y_mm")), (at(r, "place_x_mm"), at(r, "place_y_mm"))) - SAME_SPOT_CHECK_MM) < 1.0]
    check("pick_place_log.csv에 놓을 곳과 60 mm 떨어진 연습 완주 줄", bool(near), how="place.json x_mm를 물체 X − 60으로 바꿔 python 2_run_all.py n을 실행한다")
    lab4_silent(log, practice)
    lab4_restored(practice)


def lab4_silent(log, practice):
    signs = {math.copysign(1, at(r, "offset_dx_mm")) for r in practice if at(r, "offset_dx_mm")}
    check("멈추지 않는 실패 1: 오프셋 부호를 뒤집은 연습 완주 줄", len(signs) == 2, how="../D6/offset.json의 dx_mm, dy_mm 부호를 뒤집어 python 2_run_all.py 0을 실행한다. 끝나면 되돌린다. 실습 1 줄과 부호가 반대인 줄이 필요하다")
    typo = [r for r in practice if r.get("place_spot") == "single" and r.get("object_name") == CLASS_B]
    check(f"멈추지 않는 실패 2: 클래스 이름 오타로 단일 자리로 간 연습 완주 줄 ({CLASS_B})", bool(typo), how=f"place.json by_class의 「{CLASS_B}」을 「{CLASS_B}x」로 고치고 TARGET을 {CLASS_B} 번호로 바꿔 python 2_run_all.py 0을 실행한다. 끝나면 python 3_sort_spots.py로 되돌린다")
    swap = [r for r in practice if at(r, "do_on_waypoint") == 3 and at(r, "do_off_waypoint") == 2]
    check("멈추지 않는 실패 3: DO를 3번에서 켜고 2번에서 끈 연습 줄", bool(swap), how="1_pick_place.py 맨 위 GRIP_AT = 3, RELEASE_AT = 2로 바꿔 python 1_pick_place.py를 실행한다. 끝나면 2, 5로 되돌린다")
    check("멈추지 않는 실패 4: 2단계 멈춤 뒤 1_pick_place.py만 실행한 완주 줄", stale_run(log, practice), how="TARGET = 9로 2단계에서 멈춘 직후, TARGET을 되돌리기 전에 python 1_pick_place.py만 실행한다")


def stale_run(log, practice):
    """run_log.csv의 연습 2단계 멈춤 줄 시각과 그 다음 run_log 줄 시각 사이에 1_pick_place.py가 남긴 완주 줄이 있는가."""
    times = sorted(r.get("시각") or "" for r in log)
    for stop in stage_stops(log, "연습", "2단계"):
        start = stop.get("시각") or ""
        later = [t for t in times if t > start]
        end = later[0] if later else "9999"
        if any(start <= (r.get("time") or "") <= end for r in practice):
            return True
    return False


def lab4_restored(practice):
    target = const_of(TARGET_FILE, "TARGET")
    check("되돌림: D5 TARGET이 망가뜨린 값 9가 아닌 정수", target is not None and target != 9, f"지금 TARGET {target:g}" if target is not None else "../D5/2_pick_target.py 맨 위 TARGET = 숫자 줄을 읽지 못했다. 파일이 있고 TARGET이 정수인지 본다", fail="범위 밖" if TARGET_FILE.exists() else "없음")
    check("되돌림: D6 T_base_cam.json", Path("../D6/T_base_cam.json").exists(), how="이름을 바꿨으면 원래 이름 T_base_cam.json으로 되돌린다")
    place = read_json(PLACE_PATH)
    y = num(place.get("y_mm"))
    check("되돌림: D7 place.json y_mm가 -400이 아님", y is not None and y != -400, f"지금 y_mm {y:g}" if y is not None else "", fail="범위 밖" if y == -400 else "없음", how="D7 폴더에서 python 0_make_sample.py를 실행해 되돌린다")
    restored = place.get("practice") is not True or (place.get("x_mm"), place.get("y_mm")) == (680.0, 260.0)
    check("되돌림: D7 place.json이 연습 값 (X 680.0, Y 260.0)", bool(place) and restored, f"지금 X {place.get('x_mm')}, Y {place.get('y_mm')}", fail="범위 밖" if place else "없음", how="D7 폴더에서 python 0_make_sample.py를 실행한다 (실습실 값 파일이면 강사가 만든 사본으로 되돌린다)")
    lab4_offset_restored(practice)
    check("되돌림: place.json by_class 두 자리", len(spots_of(place)) >= 2, how="python 3_sort_spots.py를 다시 실행한다")


def lab4_offset_restored(practice):
    offset = read_json(OFFSET_PATH)
    first = practice[0] if practice else {}
    want = (at(first, "offset_dx_mm"), at(first, "offset_dy_mm"))
    got = (num(offset.get("dx_mm")), num(offset.get("dy_mm")))
    ok = None not in want and None not in got and all(abs(g - w) <= 0.01 for g, w in zip(got, want))
    check("되돌림: D6 offset.json이 실습 1 줄의 오프셋과 같음", ok, f"offset.json {got[0]:g}, {got[1]:g}" if ok else "", fail="범위 밖" if offset else "없음", how="부호를 뒤집었으면 실습 1 줄의 offset_dx_mm, offset_dy_mm 값으로 되돌린다. 파일이 없으면 D7 폴더에서 python 0_make_sample.py")


def lab5_real(log):
    real = [r for r in log if r.get("모드") == "실습실" and not PRACTICE4_START <= hhmm(r, "시각") < PRACTICE5_START]
    stops = [r for r in real if r.get("결과") != "완주"]
    names = "".join(f" / {hhmm(r, '시각')} {r.get('결과')}" for r in stops)
    done = len(real) - len(stops)
    check("run_log.csv에 실습실 줄", bool(real), f"완주 {done}회, 멈춤 {len(stops)}회{names}" if real else "python 2_run_all.py real 을 먼저 실행한다 (실습 3). 연습 줄은 세지 않는다")
    rerun = [r for r in real if r.get("결과") == "완주" and hhmm(r, "시각") >= PRACTICE5_START]
    check(f"실습 5의 real 재실행 완주 줄 (시각 {PRACTICE5_START} 이후)", bool(rerun), how="고친 뒤 python 2_run_all.py real을 한 번 더 실행한다. 경로 표를 읽고 비상정지 옆 사람을 확인한 뒤 Enter")


def lab5_chain():
    data = read_json(CAP / "error_chain.json")
    rows = data.get("rows") if isinstance(data.get("rows"), list) else []
    days = {r.get("day"): r for r in rows if isinstance(r, dict)}
    ok = len(rows) >= 2 and ("D6" not in days or "D7" not in days or num(data.get("gain_pct")) is not None)
    gain = num(data.get("gain_pct"))
    found = ", ".join(days) + (f" 줄, 오프셋 효과 {gain:+.0f}%" if gain is not None else " 줄")
    check("captures/error_chain.json (D2~D7 mm 오차 표와 오프셋 효과 %)", ok, found, how="빈칸(오프셋 효과 식)을 채워 python 5_error_chain.py를 실행한다. mm_error.json이 두 날 이상 있어야 한다")


def main():
    log, pick = read_csv(RUN_LOG), read_csv(PICK_LOG)
    practice, real = split_pick(pick)
    place = read_json(PLACE_PATH)
    on_real = is_real_notebook(place)
    print(f"이 노트북: {'실행' if on_real else '연습'} 노트북 (../D7/place.json의 practice가 {'false' if on_real else 'true이거나 파일이 없다'})")
    lab1(practice)
    if on_real:
        print("실습 2. 연습 장면 5개 통합 실행\n  연습 노트북에서 확인한다. 이 노트북은 건너뛴다")
        lab3(log, real, place)
        print("실습 4. 일부러 망가뜨리고 멈춘 단계 찾기\n  연습 노트북에서 확인한다. 이 노트북은 건너뛴다")
    else:
        lab2(log, practice, place)
        print("실습 3. 강사와 함께 실습실 장비로 3회 완주\n  실행 노트북에서 확인한다. 이 노트북은 건너뛴다")
        lab4(log, practice)
    print("실습 5. 실행 기록 정리하고 결과 보고")
    if on_real:
        lab5_real(log)
    lab5_chain()


EXTRAS = [  # (실습, 만들어지는 파일, 만드는 명령). 「모두 통과」에는 넣지 않는다
    ("실습 1", "captures/do_timeline.png", "python 1a_do_timeline_png.py"),
    ("실습 1", "captures/wait_sweep.csv", "python 1b_wait_sweep.py"),
    ("실습 2", "captures/stage_spread.csv", "python 2a_stage_spread.py"),
    ("실습 3", "captures/do_delay_sweep.csv", "python 3b_do_delay_sweep.py"),
    ("실습 4", "captures/break_all.csv", "python 4c_break_all.py"),
    ("실습 4", "captures/failure_table.csv", "python 4b_failure_table.py"),
    ("실습 5", "captures/throughput.csv", "python 5b_throughput.py"),
]


def extras():
    """더 해 보는 실습이 만든 파일이 있는지만 보여 준다. 없어도 남은 항목으로 세지 않는다."""
    print("더 해 보기 (「모두 통과」와 상관없다)")
    for lab, path, command in EXTRAS:
        made = Path(path).exists()
        print(f"  {'있음' if made else '없음'}  {lab} {path}{'' if made else '  ' + command + '로 만든다'}")


if __name__ == "__main__":
    if not Path("submit.py").exists():
        raise SystemExit("터미널이 code/D8 폴더가 아닙니다. cd code/D8로 옮긴 뒤 다시 실행하세요.")
    main()
    extras()
    print("모두 통과" if not missing else f"남은 항목 {len(missing)}개")
