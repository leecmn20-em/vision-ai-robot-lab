"""D1 제출 확인 — 오늘 낼 파일이 있는지 보고, 줄자와 자로 잰 값을 넣는다.

실행: python submit.py
- 아래 세 변수에 직접 잰 값(mm)을 숫자로 넣는다. 나머지 값은 스크립트가 captures 폴더에 저장한 파일에서 읽는다.
- 실습마다 항목이 「통과」인지 본다. 마지막 줄이 「모두 통과」면 강사에게 보여 준다.
"""

import csv
import json
from pathlib import Path

# 오전 장면 과제: 줄자로 카메라 앞면에서 작업대 바닥 가운데까지 (mm)
RULER_FLOOR_MM = 420
# 오전 장면 과제: 손이 depth 창에서 검게 바뀐 높이에서 카메라 앞면까지 (mm)
RULER_NEAR_MM = 180
# 실습 3: 자로 잰 물체 높이 (mm). 이름은 2_capture.py에 준 이름과 같게. 물체는 50 mm 이하. 예: {"box": 45, "tape": 42, "block": 30}
RULER_HEIGHT_MM = {"box": 50, "metal": 30, "handle": 25}

CAP = Path("captures")
LIVE_NAMES = ["floor", "box", "metal", "black", "clear", "near"]
HEIGHT_WARN_MM = 5  # 높이 오차가 이보다 크면 다시 재라고 알린다 (통과 여부는 바꾸지 않는다)
missing = []

# ksize 5 noise median 0.049mm
# ksize 3 noise median 0.061mm


def check(label, ok, detail="", fail="없음", passed="통과"):
    """항목 하나를 출력하고, 통과가 아니면 남은 항목에 넣는다."""
    print(f"  {passed if ok else fail}  {label}{'  ' + detail if detail else ''}")
    if not ok:
        missing.append(label)


def check_ruler(label, value, low, high):
    """자로 잰 값이 숫자로 들어 있고 low~high mm 안인지 본다."""
    fail = "없음" if value is None else "범위 밖"
    check(f"{label} ({low}~{high} mm)", in_range(value, low, high), str(value), fail)


def in_range(value, low, high):
    return isinstance(value, (int, float)) and low <= value <= high


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def height_detail(name, ruler, floor, top, last_shot):
    """높이 항목에 붙일 설명과, 오차가 HEIGHT_WARN_MM보다 큰지를 돌려준다."""
    if name not in last_shot:
        if name == "sample":
            return "sample은 0_make_sample.py 연습용 이름이다. 실제 물체 이름으로 2_capture.py를 찍는다", False
        return f"capture_log.csv에 {name} 촬영 기록이 없다. python 2_capture.py {name}부터 한다", False
    if not floor or not top:
        lack = [label for label, values in (("바닥(마우스 오른쪽 버튼 클릭)", floor), ("윗면(드래그)", top)) if not values]
        return f"{', '.join(lack)} 값이 없다. 마지막 촬영 뒤에 4_depth_click.py로 잰다", False
    height = floor[-1] - top[-1]
    detail = f"바닥 {floor[-1]:.1f} − 윗면 {top[-1]:.1f} = 높이 {height:.1f} mm, 자 {ruler} mm"
    if height <= 0:
        return detail + ". 높이가 0 이하다. 바닥은 마우스 오른쪽 버튼 클릭, 윗면은 드래그인데 거꾸로 눌렀는지 보고 다시 잰다", False
    if not isinstance(ruler, (int, float)):
        return detail, False
    error = height - ruler
    detail += f", 오차 {error:+.1f} mm"
    if abs(error) <= HEIGHT_WARN_MM:
        return detail, False
    detail += f". {HEIGHT_WARN_MM} mm 안이 정상이다. 물체 바로 옆 바닥과 윗면을 다시 재거나 자 값을 확인한다"
    return detail, True


def morning():
    print("오전 실습")
    for name in LIVE_NAMES:
        check(f"captures/live_{name}.png", (CAP / f"live_{name}.png").exists())
    check_ruler("RULER_FLOOR_MM", RULER_FLOOR_MM, 100, 1500)
    check_ruler("RULER_NEAR_MM", RULER_NEAR_MM, 50, 1000)


def lab1():
    print("실습 1")
    rows = {r["name"]: r for r in read_csv(CAP / "capture_log.csv")}
    shot = "" if rows else "2_capture.py로 찍은 기록이 없다. 0_make_sample.py 연습용 영상은 세지 않는다"
    for name in ["color.png", "depth.tiff", "depth_vis.png"]:
        check(f"captures/{name}", (CAP / name).exists() and bool(rows), shot)
    for name in ["box", "metal"]:
        r = rows.get(name)
        check(f"2_capture.py {name} 촬영", r is not None, f"빈 픽셀 {r['nan_ratio_pct']}%" if r else "")
        check(f"captures/depth_vis_{name}.png", (CAP / f"depth_vis_{name}.png").exists())
    if rows:
        r = list(rows.values())[-1]
        same = (r["color_h"], r["color_w"]) == (r["depth_h"], r["depth_w"])
        check("컬러와 depth 크기가 같다", same, f"컬러 {r['color_h']}x{r['color_w']}, depth {r['depth_h']}x{r['depth_w']}")


def lab3():
    print("실습 3")
    clicks = read_csv(CAP / "clicks.csv")
    last_shot = {r["name"]: r.get("shot") for r in read_csv(CAP / "capture_log.csv")}  # 물체마다 마지막 촬영 시각
    check("RULER_HEIGHT_MM에 물체 3개", len(RULER_HEIGHT_MM) >= 3, str(RULER_HEIGHT_MM))
    for name, ruler in RULER_HEIGHT_MM.items():
        # 물체를 다시 찍었으면 그 뒤에 잰 클릭만 쓴다. 앞 촬영의 값과 섞이지 않게 한다
        mine = [r for r in clicks if r["name"] == name and r.get("shot") == last_shot.get(name)]
        floor = [float(r["z_mm"]) for r in mine if r["kind"] == "floor"]
        top = [float(r["z_mm"]) for r in mine if r["kind"] == "region"]
        ok = bool(floor and top) and floor[-1] > top[-1] and in_range(ruler, 1, 300)
        detail, big_error = height_detail(name, ruler, floor, top, last_shot)
        passed = "통과(오차 큼)" if big_error else "통과"
        check(f"{name} 높이 (바닥 마우스 오른쪽 버튼 클릭 + 윗면 드래그)", ok, detail, passed=passed)
    points = {}
    for r in clicks:  # 2_capture.py로 찍은 마지막 촬영의 클릭만 센다. 0_make_sample.py 연습 클릭은 빠진다
        if r["kind"] == "point" and r.get("shot") == last_shot.get(r["name"]):
            points.setdefault(r["name"], []).append(float(r["z_mm"]))
    five = {name: z for name, z in points.items() if len(z) >= 5}
    detail = ", ".join(f"{name}: 한 점 {len(z)}번 최대 − 최소 {max(z) - min(z):.1f} mm" for name, z in five.items())
    detail = detail or "2_capture.py로 마지막에 찍은 물체를 4_depth_click.py에서 한 점 5번 클릭한다. 「빈 픽셀」이 뜬 클릭과 0_make_sample.py 연습 클릭은 세지 않는다"
    check("장면 과제: 한 물체 윗면 한 점 클릭 5번 이상", bool(five), detail)


def lab4():
    print("실습 4")
    series = {}
    for folder in ["exp_a", "exp_b", "exp_c"]:
        d = CAP / folder
        jitter = read_json(d / "jitter.json")
        series[folder] = read_json(d / "series.json").get("exposure_ms")
        ok = (d / "jitter_map.png").exists() and "median_mm" in jitter and series[folder] is not None
        detail = f"노출 {series[folder]} ms, 잰 픽셀 {jitter.get('valid_all_pct')}%, 노이즈 중앙값 {jitter.get('median_mm')} mm" if ok else ""
        check(f"captures/{folder} (jitter_map.png, jitter.json, series.json)", ok, detail)
    a, b, c = series["exp_a"], series["exp_b"], series["exp_c"]
    check("exp_b는 exp_a와 노출이 다르다", a is not None and b is not None and a != b)
    check("exp_c는 노출을 처음 값으로 되돌려 찍었다 (exp_a와 같다)", a is not None and a == c)


if __name__ == "__main__":
    if not Path("submit.py").exists():
        raise SystemExit("터미널이 code/D1 폴더가 아닙니다. cd code/D1로 옮긴 뒤 다시 실행하세요.")
    morning()
    lab1()
    lab3()
    lab4()
    print("모두 통과" if not missing else f"남은 항목 {len(missing)}개")
