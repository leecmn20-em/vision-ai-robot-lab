"""D5 제출 확인 — 오늘 낼 파일이 있는지 보고, 파일에서 읽은 값을 요약한다.

실행: python submit.py
- 손으로 넣을 값은 없다. 모든 값은 스크립트가 저장한 파일에서 읽는다. 연습 장면(captures/sample 폴더)과 그 결과는 세지 않는다.
- 실습마다 항목이 「통과」인지 본다. 마지막 줄이 「모두 통과」면 강사에게 보여 준다.
"""

import csv
import json
import math
import re
from pathlib import Path
from statistics import median, stdev

import cv2
import numpy as np

CAP = Path("captures")
SCENES = Path("scenes")
SCENE_NAMES = ["기준", "닿음", "가장자리"]
SCORE_MINS = ["0.3", "0.5", "0.7", "0.9"]
INJECT_NAMES = ["기준", "가림_절반", "가림_대부분", "어둡게", "밝게", "모르는물체"]
TRIALS = 10  # 실습 4의 시험 횟수. runs.csv의 앞 10줄이 실습 4다
missing = []


def check(label, ok, detail="", fail="없음", passed="통과"):
    """항목 하나를 출력하고, 통과가 아니면 남은 항목에 넣는다."""
    print(f"  {passed if ok else fail}  {label}{'  ' + detail if detail else ''}")
    if not ok:
        missing.append(label)


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def number(value, low, high):
    """값이 low~high 사이의 숫자인가."""
    x = to_float(value)
    return x is not None and low <= x <= high


def read_csv(path):
    try:
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_image(path, flags):
    """그림 파일을 읽는다. 없거나 깨졌으면 None. 한글 폴더 이름(scenes/기준)도 읽도록 np.fromfile로 읽는다."""
    try:
        data = np.fromfile(path, np.uint8)
        return cv2.imdecode(data, flags) if data.size else None
    except (OSError, cv2.error):
        return None


def empty_pct(depth):
    """depth에서 값이 없는(NaN 또는 0) 픽셀의 비율(%)."""
    return 100 * float(np.mean(~(np.isfinite(depth) & (depth > 0))))


def read_source(name, pattern):
    try:
        found = re.search(pattern, Path(name).read_text(encoding="utf-8"), re.MULTILINE)
    except OSError:
        return None
    return found[1] if found else None


def check_file(path, image, how, found=""):
    """그림 파일이 읽히는지 본다. how는 없을 때 만드는 방법이다."""
    label = path.as_posix()
    if image is not None:
        check(label, True, found)
    elif path.exists():
        check(label, False, f"파일이 비었거나 깨졌다. 지우고 {how}")
    else:
        check(label, False, how)


def check_detect_checks():
    """검출 점검 세 가지(1d, 1e, 1f)의 결과 파일. 연습 결과는 captures/sample에 생겨 세지 않는다."""
    roi = read_csv(Path("roi_check.csv"))
    kinds = [r.get("kind") for r in roi]
    check("roi_check.csv (작업 영역 판정)", bool(roi) and all(k in ("in", "edge", "out") for k in kinds),
          f"물체 {len(roi)}개: 안 {kinds.count('in')}, 걸침 {kinds.count('edge')}, 밖 {kinds.count('out')}" if roi else
          "python 1d_roi.py를 실행한다 (빈칸 1을 먼저 채운다)")
    roi_px = read_source("2_pick_target.py", r"^ROI_PX[^=\n]*=\s*(\([^)\n]*\))")
    check("2_pick_target.py의 ROI_PX (우리 작업대)", roi_px is not None, f"ROI_PX = {roi_px}" if roi_px else
          "2_pick_target.py 맨 위 ROI_PX = None을 작업대 모서리 (u0, v0, u1, v1)로 고치고 python 1d_roi.py를 다시 실행한다")
    dup = Path("dup_pairs.csv")
    pairs = read_csv(dup)
    check("dup_pairs.csv (겹친 검출 쌍)", dup.is_file(), f"겹친 쌍 {len(pairs)}개, 그중 지움 {sum('지움' in (r.get('result') or '') for r in pairs)}개"
          if dup.is_file() else "python 1e_duplicates.py를 실행한다 (빈칸 1을 먼저 채운다)")
    rot = {r.get("angle"): r for r in read_csv(Path("rotate.csv"))}
    ok = all(a in rot for a in ("0", "90", "180", "270"))
    check("rotate.csv (0, 90, 180, 270)", ok, ", ".join(f"{a}° 짝 {rot[a].get('matched')}/{rot['0'].get('found')}" for a in ("90", "180", "270")) if ok else
          "python 1f_rotate.py를 실행한다 (빈칸 1을 먼저 채운다)")


def lab1():
    print("실습 1. 장면 찍고 검출 점검하기")
    how = "python 1_capture_scene.py로 찍는다. 카메라 없이 만든 captures/sample은 세지 않는다"
    floor = read_image(CAP / "floor_depth.tiff", cv2.IMREAD_UNCHANGED)
    color = read_image(CAP / "scene_color.png", cv2.IMREAD_COLOR)
    depth = read_image(CAP / "scene_depth.tiff", cv2.IMREAD_UNCHANGED)
    check_file(CAP / "floor_depth.tiff", floor, how)
    check_file(CAP / "scene_color.png", color, how)
    check_file(CAP / "scene_depth.tiff", depth, how, f"빈 픽셀 {empty_pct(depth):.1f}%" if depth is not None else "")
    if floor is not None and color is not None and depth is not None:
        sizes = [x.shape[:2] for x in (floor, color, depth)]
        check("바닥, 컬러, depth 크기가 같다", sizes[0] == sizes[1] == sizes[2], f"바닥 {sizes[0]}, 컬러 {sizes[1]}, depth {sizes[2]}",
              fail="범위 밖")
    model = Path("model.pt")
    ok = model.is_file() and model.stat().st_size > 0
    check("model.pt", ok, "" if ok else "code/D5에 없다. cp ../D4/model.pt . 로 복사하거나 조에서 고른 파일을 model.pt 이름으로 둔다")
    for name in SCENE_NAMES:
        d = SCENES / name
        color, depth = read_image(d / "scene_color.png", cv2.IMREAD_COLOR), read_image(d / "scene_depth.tiff", cv2.IMREAD_UNCHANGED)
        ok = color is not None and depth is not None
        detail = f"빈 픽셀 {empty_pct(depth):.1f}%" if ok else f"찍은 직후 보관한다: python 7_keep_scene.py save {name}. 연습_ 이름은 세지 않는다"
        check(f"scenes/{name} (scene_color.png, scene_depth.tiff)", ok, detail)
    check_detect_checks()


def object_ok(r):
    return number(r.get("class"), 0, 99) and number(r.get("z_mm"), 1, 5000) and number(r.get("angle_deg"), -90, 90) and number(r.get("nan_pct"), 0, 100)


def check_objects():
    rows = read_csv(Path("objects.csv"))
    bad = [r for r in rows if not object_ok(r)]
    if not rows:
        check("objects.csv (물체 표)", False, "python 2_pick_target.py를 실행한다 (빈칸 1을 먼저 채운다). 연습 결과는 captures/sample에 생겨 세지 않는다")
    elif bad:
        hint = "class, z_mm, angle_deg, nan_pct 중 범위를 벗어난 칸이 있다. z_mm가 nan이면 빈칸 1에 depth가 있는 픽셀 조건(valid)이 빠졌는지 보고 원래 식으로 되돌린 뒤 다시 실행한다"
        check("objects.csv (물체 표)", False, f"물체 {len(rows)}개 중 {len(bad)}개. {hint}", "범위 밖")
    else:
        check("objects.csv (물체 표)", True, f"물체 {len(rows)}개")


def check_depth_diff():
    rows = read_csv(Path("depth_check.csv"))
    if not rows:
        check("depth_check.csv (depth 방식과 비교)", False, "python 3_check_with_depth.py를 실행한다 (model.pt와 captures/floor_depth.tiff가 있어야 한다)")
        return
    dz = [(abs(to_float(r.get("dz_mm"))), r) for r in rows if to_float(r.get("dz_mm")) is not None and math.isfinite(to_float(r.get("dz_mm")))]
    detail = f"물체 {len(rows)}개, 매칭 없음 {len(rows) - len(dz)}개"
    if dz:
        worst = max(dz, key=lambda p: p[0])[1]
        detail += f", ΔZ가 가장 큰 물체 #{worst.get('no')} ΔZ {worst.get('dz_mm')} mm"
    check("depth_check.csv (depth 방식과 비교)", True, detail)


def scene_rows():
    return {r.get("scene"): r for r in read_csv(SCENES / "summary.csv")}


def check_summary():
    rows = scene_rows()
    lacking = [n for n in SCENE_NAMES if not number((rows.get(n) or {}).get("found"), 1, 999)]
    detail = ", ".join(f"{n} {rows[n]['found']}개" for n in SCENE_NAMES if n in rows) if not lacking else ""
    if lacking:
        detail = (f"{', '.join(lacking)} 장면의 물체 표가 없다. 장면마다 python 7_keep_scene.py load 이름 → python 2_pick_target.py → "
                  "python 7_keep_scene.py save 이름을 한 뒤 python 7_keep_scene.py table을 실행한다")
    check("scenes/summary.csv (세 장면 비교 표)", not lacking, detail)


def lab2():
    print("실습 2. 빈칸 1 채우고 물체 표 만들기")
    check_objects()
    check_depth_diff()
    check_summary()


def target_ok(d):
    return number(d.get("class"), 0, 99) and number(d.get("u"), 0, 9999) and number(d.get("v"), 0, 9999) \
        and number(d.get("z_mm"), 1, 5000) and number(d.get("angle_deg"), -90, 90)


def check_target(label, path, how):
    d = read_json(path)
    ok = target_ok(d)
    if ok:
        detail = f"{d.get('name', '')} u {d['u']}  v {d['v']}  Z {d['z_mm']} mm  각도 {d['angle_deg']}°"
        check(label, True, detail)
    else:
        check(label, False, how if not d else "class, u, v, z_mm, angle_deg 중 숫자가 아니거나 범위를 벗어난 칸이 있다. " + how, "범위 밖" if d else "없음")
    return d if ok else None


def rotation_detail(before, after):
    """돌리기 전과 후의 바뀐 양, 그리고 각도가 거의 안 바뀌었는지."""
    da = (after["angle_deg"] - before["angle_deg"] + 90) % 180 - 90
    raw = after["angle_deg"] - before["angle_deg"]
    detail = f"바뀐 양 u {after['u'] - before['u']:+.1f} px  v {after['v'] - before['v']:+.1f} px  angle_deg {da:+.1f}° (돌린 뒤 − 돌리기 전 {raw:+.1f}°를 ±90° 안으로 접은 값)"
    if abs(da) < 30:
        return detail + ". 약 90° 돌렸는데 각도가 거의 안 바뀌었다. 물체를 정말 돌렸는지 본다. 원통(TARGET = 2)이면 정상이다", True
    return detail, False


def check_scene_targets():
    rows = scene_rows()
    lacking = [n for n in SCENE_NAMES if not (number((rows.get(n) or {}).get("z_mm"), 1, 5000) and number((rows.get(n) or {}).get("score"), 0, 1))]
    detail = "" if not lacking else (f"{', '.join(lacking)} 장면에 목표 값이 없다. 빈칸 2를 채운 뒤 장면마다 python 7_keep_scene.py load 이름 → "
                                      "python 2_pick_target.py → python 7_keep_scene.py save 이름을 다시 하고 python 7_keep_scene.py table을 실행한다")
    check("scenes/summary.csv의 세 장면에 목표 값(점수, Z)", not lacking, detail)


def lab3():
    print("실습 3. 빈칸 2 채우고 target.json 만들기")
    run = "목표 물체를 놓고 python 2_pick_target.py를 실행한다 (빈칸 2와 TARGET을 먼저 고친다). 목표 물체를 치우고 실행했다면 없는 것이 정상이다. 다시 놓고 실행하면 생긴다"
    check_target("target.json", Path("target.json"), run)
    png = (CAP / "target.png").is_file()
    check("captures/target.png", png, "" if png else "python 2_pick_target.py를 실행하면 만들어진다")
    before = check_target("target_before.json (돌리기 전)", Path("target_before.json"), "python 2_pick_target.py를 실행한 뒤 cp target.json target_before.json")
    d = read_json(Path("target_rot90.json"))
    after = d if target_ok(d) else None
    detail, warn = rotation_detail(before, after) if before and after else ("", False)
    how = "물체를 약 90° 돌려 찍고 python 2_pick_target.py를 다시 실행한 뒤 cp target.json target_rot90.json"
    check("target_rot90.json (약 90° 돌린 뒤)", after is not None, detail or ("class, u, v, z_mm, angle_deg가 범위 밖이다. " + how if d else how),
          "범위 밖" if d and after is None else "없음", "통과(각도 변화 작음)" if warn else "통과")
    check_scene_targets()


def check_runs(rows):
    found = [r for r in rows if r.get("target_found") == "1"]
    detail = f"{len(rows)}회, 목표 물체를 찾은 회 {len(found)}"
    z = [to_float(r.get("z_mm")) for r in found]
    z = [x for x in z if x is not None]
    if len(z) >= 2:
        mid = median(z)
        far = max(range(len(z)), key=lambda i: abs(z[i] - mid))
        detail += f", Z 중앙값 {mid:.1f} mm, 가장 먼 회 {far + 1}번 (차이 {abs(z[far] - mid):.1f} mm)"
    if len(rows) >= TRIALS:
        check(f"runs.csv ({TRIALS}회)", True, detail)
    else:
        how = ("물체 자리를 바꿔 python 1_capture_scene.py → python 2_pick_target.py를 10번 한다. 실습 4를 시작할 때 rm runs.csv로 지운 뒤부터 센다. "
               "연습 줄은 captures/sample에 쌓여 세지 않는다")
        check(f"runs.csv ({TRIALS}회)", False, f"{len(rows)}회. {how}" if rows else how, "범위 밖" if rows else "없음")


def check_intrinsics():
    d = read_json(Path("intrinsics.json"))
    ok = bool(d) and d.get("practice") is not True and all(number(d.get(k), 0.001, 99999) for k in ("fx", "fy", "cx", "cy"))
    detail = "" if ok else "code/D6에서 python 1_save_intrinsics.py를 실행하고 만들어진 intrinsics.json을 code/D5에 복사한다 (연습 값이면 실습실 카메라에서 다시 읽는다)"
    check("intrinsics.json (내부 파라미터)", ok, detail, "범위 밖" if d else "없음")


def check_repeat():
    rows = read_csv(Path("repeat.csv"))
    cols = {k: [to_float(r.get(k)) for r in rows] for k in ("u", "v", "z_mm")}
    good = len(rows) >= TRIALS and all(x is not None for v in cols.values() for x in v)
    detail = (f"{len(rows)}회, u 표준편차 {stdev(cols['u']):.2f} px  v {stdev(cols['v']):.2f} px  Z {stdev(cols['z_mm']):.3f} mm" if good else
              "목표 물체를 건드리지 않고 python 8_repeat_std.py reset 뒤 python 1_capture_scene.py → python 2_pick_target.py → python 8_repeat_std.py add를 10번 한다"
              + (f" (지금 {len(rows)}줄)" if rows else ""))
    check(f"repeat.csv (같은 자리 {TRIALS}회)", good, detail, "범위 밖" if rows else "없음")


def lab4():
    print("실습 4. 물체 자리를 바꿔 10회 시험")
    check_runs(read_csv(Path("runs.csv"))[:TRIALS])
    check_intrinsics()
    check_repeat()


def check_score_min():
    counts = {}
    for r in read_csv(Path("runs.csv"))[TRIALS:]:
        x = to_float(r.get("score_min"))
        if x is not None:
            counts[f"{x:g}"] = r.get("found")  # 같은 SCORE_MIN을 여러 번 실행하면 마지막 값
    for t in SCORE_MINS:
        how = f"detector.py의 SCORE_MIN 값을 {t}(으)로 바꾼 뒤 python 2_pick_target.py를 실행한다 (실습 4의 10회 뒤 줄만 센다)"
        check(f"runs.csv에 SCORE_MIN {t} 실행 줄", t in counts, f"찾은 물체 {counts[t]}개" if t in counts else how)


def check_setting():
    target = read_source("2_pick_target.py", r"^TARGET = (\d+)")
    score_min = read_source("detector.py", r"^SCORE_MIN = ([\d.]+)")
    ok = target is not None and number(score_min, 0.01, 0.99)
    if ok:
        print(f"      조 설정: TARGET = {target}, SCORE_MIN = {score_min}")
    else:
        check("조 설정 TARGET, SCORE_MIN", False, "2_pick_target.py 맨 위에 TARGET = 번호 줄이, detector.py에 SCORE_MIN = 0.01~0.99 숫자 줄이 있어야 한다", "범위 밖")
    runs = read_csv(Path("runs.csv"))
    ran = bool(runs) and number(runs[-1].get("found"), 0, 999)
    last = f"마지막 실행: 찾은 물체 {runs[-1].get('found')}개, 목표 물체 {'찾음' if runs[-1].get('target_found') == '1' else '못 찾음'}" if ran else ""
    check_target("target.json (조 설정으로 다시 실행)", Path("target.json"), "조 설정으로 실패한 회의 물체 자리를 다시 놓고 python 1_capture_scene.py → python 2_pick_target.py를 실행한다. 목표 물체가 보이는 장면이어야 한다")
    if last:
        print(f"      {last}")


def check_inject():
    rows = {r.get("case"): r for r in read_csv(Path("inject.csv"))}
    for name in INJECT_NAMES:
        r = rows.get(name)
        ok = r is not None and bool(r.get("stage")) and number(r.get("nan_pct"), 0, 100)
        how = f"장면을 만든 뒤 python 1_capture_scene.py → python 6_inject.py {name}" + (" (기준은 가장 먼저)" if name == "기준" else "") + ". 연습 결과(captures/sample)는 세지 않는다"
        check(f"inject.csv 「{name}」 줄", ok, f"{r['stage']}, 찾은 물체 {r.get('found')}개, 빈 픽셀 {r['nan_pct']}%" if ok else how)
    retry = [c for c in rows if c and "@" in c]
    check("inject.csv에 이름@설명 줄 (SCORE_MIN을 낮춰 다시)", bool(retry), ", ".join(retry) if retry else
          "멈춘 단계가 가장 앞선 이름(README 실습 5의 5번 규칙)을 SCORE_MIN 한 단계 낮춰 python 6_inject.py 이름@SCORE_MIN0.3처럼 다시 실행한다")


def lab5():
    print("실습 5. 실패 원인 확인하고 조 설정 정하기")
    check_score_min()
    check_inject()
    check_setting()


EXTRAS = [  # (실습, 만들어지는 파일, 만드는 명령). 「모두 통과」에는 넣지 않는다
    ("실습 1", "captures/missing_where.png", "python 1b_missing_where.py"),
    ("실습 1", "multi_frame.csv", "python 1c_multi_frame.py"),
    ("실습 1", "speed.csv", "python 1g_speed.py"),
    ("실습 1", "mask_edge.csv", "python 1h_mask_edge.py"),
    ("실습 2", "z_methods.csv", "python 2b_z_methods.py"),
    ("실습 2", "captures/check_view.png", "python 2c_check_view.py"),
    ("실습 2", "cam_xyz.csv", "python 2d_cam_xyz.py"),
    ("실습 2", "score_iou.csv", "python 2e_score_iou.py"),
    ("실습 3", "angle_steps.csv", "python 3b_angle_steps.py"),
    ("실습 3", "pick_order.json", "python 5_pick_order.py"),
    ("실습 3", "top_surface.csv", "python 3c_top_surface.py"),
    ("실습 3", "plane_tilt.csv", "python 3d_plane_tilt.py"),
    ("실습 3", "captures/gripper_clear.png", "python 3e_gripper_clear.py"),
    ("실습 4", "captures/mm_error.json", "python 4_mm_error.py"),
    ("실습 4", "target_size.json", "python 4b_target_size.py"),
    ("실습 4", "captures/runs_map.png", "python 4c_runs_map.py"),
    ("실습 4", "live_loop.csv", "python 4d_live_loop.py"),
    ("실습 5", "score_sweep.csv", "python 6b_score_sweep.py"),
]


def extras():
    """더 해 보는 실습이 만든 파일이 있는지만 보여 준다. 없어도 남은 항목으로 세지 않는다."""
    print("더 해 보기 (「모두 통과」와 상관없다)")
    for lab, path, command in EXTRAS:
        made = Path(path).exists()
        print(f"  {'있음' if made else '없음'}  {lab} {path}{'' if made else '  ' + command + '로 만든다'}")


if __name__ == "__main__":
    if not Path("submit.py").exists():
        raise SystemExit("터미널이 code/D5 폴더가 아닙니다. cd code/D5로 옮긴 뒤 다시 실행하세요.")
    for lab in (lab1, lab2, lab3, lab4, lab5):
        lab()
    extras()
    print("모두 통과" if not missing else f"남은 항목 {len(missing)}개")
