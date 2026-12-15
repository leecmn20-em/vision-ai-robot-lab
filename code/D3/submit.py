"""D3 제출 확인 — 오늘 낼 파일이 있는지 보고, 칠판에서 옮기거나 자로 잰 값을 넣는다.

실행: python submit.py
- 아래 변수에 칠판 값과 직접 잰 값을 숫자로 넣는다. 나머지 값은 스크립트가 captures, blobs, labels, excluded, review 폴더에 저장한 파일에서 읽는다.
- 연습(captures/sample 폴더)으로 만든 사진과 contour는 세지 않는다.
- 실습마다 항목이 「통과」인지 본다. 마지막 줄이 「모두 통과」면 강사에게 보여 준다.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

# 오늘 아침: 칠판의 클래스 수 (개)
CLASS_COUNT = None
# 오늘 아침: 칠판의 클래스마다 모을 목표 contour 수 (개)
TARGET_PER_CLASS = None
# 실습 1: 자로 잰 클래스별 물체 높이 (mm). D2 실습 2처럼 잰다. {클래스 번호: 높이}, 예: {1: 52, 2: 30}
CLASS_HEIGHT_MM = {1: 80, 2: 45}
# 실습 2: 한 장에 놓은 물체 수 (개)
OBJECTS_PER_SHOT = 2
# 실습 2: 한 장에 놓은 수가 위와 다른 사진만 {사진 번호: 개수}, 예: {6: 8}
PLACED_EXCEPTIONS = {}
# 실습 2: 줄자로 잰, D5에서 물체를 놓을 범위의 가로 (mm)
WORKSPACE_WIDTH_MM = None
# 실습 2: 같은 범위의 세로 (mm)
WORKSPACE_HEIGHT_MM = None

# 실습 2: 물체를 2개만 놓은 사진 번호의 (처음, 끝). 전부 놓은 20장을 먼저 찍고 이어서 60장을 찍었으면 (20, 79)
TWO_OBJECT_SHOTS = None
SHOT_KINDS = ["자리", "각도", "빽빽", "어수선", "D5조건"]  # 필요한 장수 안에서 찍는다. 「실패」 사진 2장은 시간이 남는 조만 찍고 여기서 보지 않는다
BLOB_DIRS = ["blobs", "labels", "excluded"]
missing = []


def check(label, ok, detail="", fail="없음", passed="통과", todo=""):
    """항목 하나를 출력하고, 통과가 아니면 남은 항목에 넣는다. todo(다음에 할 일)는 통과가 아닐 때만 덧붙인다."""
    text = detail if ok or not todo else f"{detail}. {todo}" if detail else todo
    print(f"  {passed if ok else fail}  {label}{'  ' + text if text else ''}")
    if not ok:
        missing.append(label)


def check_ruler(label, value, low, high, unit=" mm", detail=""):
    """값이 숫자로 들어 있고 low~high 안인지 본다."""
    fail = "없음" if value is None else "범위 밖"
    hint = f"({low}~{high}{unit})"
    shown = detail or (f"맨 위 변수에 숫자를 넣는다 {hint}" if value is None else f"{value} {hint}")
    check(label, in_range(value, low, high), shown, fail)


def in_range(value, low, high):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high


def as_dict(value):
    return value if isinstance(value, dict) else {}


def two_object_range():
    """TWO_OBJECT_SHOTS가 (처음, 끝) 꼴이면 그대로, 아니면 None."""
    r = TWO_OBJECT_SHOTS
    ok = isinstance(r, (tuple, list)) and len(r) == 2 and all(isinstance(v, int) and v >= 0 for v in r) and r[0] <= r[1]
    return tuple(r) if ok else None


def placed_count(shot):
    """사진 번호 shot에 놓은 물체 수. PLACED_EXCEPTIONS, TWO_OBJECT_SHOTS 범위(2개), OBJECTS_PER_SHOT 순서로 본다."""
    exceptions = as_dict(PLACED_EXCEPTIONS)
    if shot in exceptions:
        return exceptions[shot]
    r = two_object_range()
    if r and r[0] <= shot <= r[1]:
        return 2
    return OBJECTS_PER_SHOT


def read_csv(path):
    if not path.exists():
        return []
    try:
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error):
        return []


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def shot_counts(folder):
    """폴더 안 npz 파일 이름(s000_0.npz)에서 사진 이름별 contour 수를 센다."""
    return Counter(p.name.split("_")[0] for p in Path(folder).rglob("*.npz"))


def find_const(name):
    """find_objects.py 맨 위의 숫자 상수(H_MIN, OBJ_MIN_H)를 읽는다. 파일이나 상수가 없으면 None."""
    path = Path("find_objects.py")
    m = re.search(rf"^{name}\s*=\s*([\d.]+)", path.read_text(encoding="utf-8"), re.MULTILINE) if path.exists() else None
    return float(m.group(1)) if m else None


def class_table():
    """3_label_blobs.py 맨 위 CLASSES의 {번호: 이름}. 이름을 아직 안 채운 줄(____)은 빈 이름으로 돌려준다."""
    path = Path("3_label_blobs.py")
    block = re.search(r"^CLASSES\s*=\s*\{(.*?)\}", path.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL) if path.exists() else None
    rows = re.findall(r"(\d+)\s*:\s*[\"']([^\"']*)[\"']", block.group(1)) if block else []
    return {int(n): ("" if "____" in name else name.strip()) for n, name in rows}


def class_numbers():
    """클래스 번호 목록. CLASSES를 읽지 못하면 CLASS_COUNT로 1번부터 센다."""
    return sorted(class_table()) or list(range(1, (CLASS_COUNT if isinstance(CLASS_COUNT, int) else 0) + 1))


def class_dir(n):
    name = class_table().get(n)
    return Path("labels") / f"{n}_{name}" if name else None


def shot_numbers():
    """captures의 color 사진 번호 목록 (연습 captures/sample은 빠진다)."""
    return sorted(p.name[6:9] for p in Path("captures").glob("color_*.png"))


def classes_problems(table, named):
    """3_label_blobs.py CLASSES를 고칠 곳을 문장으로 돌려준다. 문제가 없으면 빈 목록."""
    if not table:
        return ["3_label_blobs.py 맨 위 CLASSES를 읽지 못했다. 번호: \"이름\" 줄을 확인한다"]
    problems = []
    blank = [n for n in table if n not in named]
    if blank:
        problems.append(f"{', '.join(map(str, blank))}번 이름이 ____다. 3_label_blobs.py 맨 위 CLASSES를 클래스 표대로 고친다")
    if len(set(named.values())) < len(named):
        problems.append("이름이 서로 같은 클래스가 있다. 조원 모두 같은 이름을 쓰되 클래스끼리는 달라야 한다")
    if not isinstance(CLASS_COUNT, int):
        problems.append("CLASSES 줄 수를 칠판과 견주려면 맨 위 CLASS_COUNT에 칠판의 클래스 수가 먼저 있어야 한다")
    elif len(table) != CLASS_COUNT:
        problems.append(f"CLASSES는 {len(table)}줄인데 칠판의 클래스 수는 {CLASS_COUNT}개다. 줄을 늘리거나 줄인다")
    return problems


def morning():
    print("오늘 아침. 칠판 값")
    check_ruler("CLASS_COUNT", CLASS_COUNT, 2, 9, "개")
    check_ruler("TARGET_PER_CLASS", TARGET_PER_CLASS, 1, 1000, "개")


def lab1():
    print("실습 1. 클래스 정하기와 촬영 준비")
    table = class_table()
    named = {n: name for n, name in table.items() if name}
    problems = classes_problems(table, named)
    check("3_label_blobs.py CLASSES 이름", not problems, ". ".join(problems))
    heights = as_dict(CLASS_HEIGHT_MM)
    for n in class_numbers():
        h = heights.get(n)
        hint = f"맨 위 CLASS_HEIGHT_MM에 {n}: 높이를 넣는다. 자로 잰 mm 값이다" if h is None else ""
        check_ruler(f"CLASS_HEIGHT_MM[{n}] 클래스 {n} 높이", h, 1, 500, detail=hint)


def pair_count():
    pairs = [n for n in shot_numbers() if Path(f"captures/depth_{n}.tiff").exists()]
    return len(pairs)


SHOTS_NEEDED = 80  # 물체 3개를 전부 놓은 20장 + 둘씩 놓은 60장. 클래스 수와 상관없다


def lab2():
    print("실습 2. 사진 찍기")
    check_ruler("OBJECTS_PER_SHOT", OBJECTS_PER_SHOT, 1, 30, "개")
    check_ruler("WORKSPACE_WIDTH_MM", WORKSPACE_WIDTH_MM, 50, 3000)
    check_ruler("WORKSPACE_HEIGHT_MM", WORKSPACE_HEIGHT_MM, 50, 3000)
    check("captures/floor_depth.tiff", Path("captures/floor_depth.tiff").exists(), todo="python 1_capture_shots.py로 빈 작업대를 먼저 찍는다. 0_make_sample.py 연습 사진(captures/sample)은 세지 않는다")
    r = two_object_range()
    check("TWO_OBJECT_SHOTS", r is not None, f"사진 {r[0]}~{r[1]}번, {r[1] - r[0] + 1}장" if r else "", fail="비어 있음", todo="맨 위에 물체를 2개만 놓은 사진 번호의 (처음, 끝)을 넣는다. 예: (20, 79)")
    need = SHOTS_NEEDED
    have = pair_count()
    detail = f"color와 depth 쌍 {have}장, 필요 {need}장 (물체 3개를 전부 놓은 20장 + 둘씩 놓은 60장)"
    if need and have < need:
        detail += f". {need - have}장 더 찍는다: python 1_capture_shots.py"
    check("captures color·depth 사진 쌍", bool(need) and have >= need, detail)
    tags = [r for r in read_csv(Path("shot_tags.csv")) if (r.get("종류") or "").strip()]
    kinds = Counter((r["종류"] or "").strip() for r in tags)
    print(f"       shot_tags.csv {len(tags)}줄" + (f" ({', '.join(f'{k} {kinds[k]}' for k in SHOT_KINDS if k in kinds)})" if tags else "") + " (종류를 정해 찍은 사진의 기록. 통과 여부와 상관없다)")


def _size_mismatch(path):
    try:
        with np.load(path) as data:
            return data["color"].shape[:2] != data["mask"].shape
    except (OSError, ValueError, KeyError):
        return True  # 못 읽는 파일은 다시 만들어야 한다


def lab3():
    print("실습 3. contour 잘라 저장")
    decision = read_json(Path("hmin_decision.json"))
    check("hmin_decision.json", bool(decision) and decision.get("practice") is False, todo="python 2a_decide_hmin.py를 실행한다 (sample을 붙인 연습 결과는 세지 않는다)")
    after, const = decision.get("h_min_after"), find_const("H_MIN")
    same = after is not None and after == const
    check("find_objects.py H_MIN이 h_min_after와 같다", same, f"json {after} mm, 파일 {const} mm" if after is not None else "", todo="find_objects.py 맨 위 H_MIN을 json의 h_min_after로 고친다" if after is not None else "hmin_decision.json이 먼저 있어야 한다")
    heights = [v for v in as_dict(CLASS_HEIGHT_MM).values() if isinstance(v, (int, float))]
    lowest = min(heights) if heights else None
    lower = after is not None and lowest is not None and after < lowest
    if after is None or lowest is None:
        detail, todo = "", "hmin_decision.json과 CLASS_HEIGHT_MM이 모두 있어야 견줄 수 있다"
    else:
        detail, todo = f"H_MIN {after} mm, 가장 낮은 클래스 높이 {lowest} mm", "같거나 높으면 2a_decide_hmin.py 구간 안에서 더 낮은 값으로 다시 정한다"
    check("H_MIN이 가장 낮은 클래스 높이보다 낮다", lower, detail, todo=todo)
    shots = shot_numbers()
    total = sum((shot_counts(d) for d in BLOB_DIRS), Counter())
    uncut = [s for s in shots if total[f"s{s}"] == 0]
    check("사진마다 contour 1개 이상", bool(shots) and not uncut, f"contour 없는 사진 {len(uncut)}장 {uncut[:3]}" if shots else "", todo="python 2_crop_blobs.py를 실행한다" if shots else "captures에 사진이 없다. 실습 2의 1_capture_shots.py가 먼저다")
    if isinstance(OBJECTS_PER_SHOT, int):
        diff = [s for s in shots if total[f"s{s}"] != placed_count(int(s))]
        print(f"       contour 수가 놓은 물체 수와 다른 사진 {len(diff)}장 / 전체 {len(shots)}장 {diff[:3]} (원인을 메모에 적는다. 통과 여부와 상관없다)" + (" 많으면 TWO_OBJECT_SHOTS, PLACED_EXCEPTIONS가 실제로 놓은 수와 같은지도 본다" if diff else ""))
    files = [f for d in BLOB_DIRS for f in Path(d).rglob("*.npz")]
    bad = [f.name for f in files if _size_mismatch(f)]
    detail = f"다른 파일 {len(bad)}개 {bad[:3]}. 2_crop_blobs.py 빈칸을 [행(y), 열(x)] 순서로 고치고 blobs 폴더를 지운 뒤 다시 실행" if bad else "contour 파일이 없다. python 2_crop_blobs.py를 실행한다"
    check("contour color·mask 크기 일치", bool(files) and not bad, detail if not files or bad else "")


def lab4():
    print("실습 4. 라벨링")
    for n in class_numbers():
        d = class_dir(n)
        check(f"클래스 {n} 폴더에 contour 1개 이상", d is not None and any(d.glob("*.npz")), todo=f"{d.as_posix()}에 contour가 없다. python 3_label_blobs.py로 {n}번 키를 누른다" if d else "3_label_blobs.py 맨 위 CLASSES에서 이 번호의 이름을 채운다")
    left = sum(shot_counts("blobs").values())
    check("blobs에 남은 contour 0개", Path("labels").is_dir() and left == 0, f"{left}개 남음" if left else "", todo="python 3_label_blobs.py로 이어서 라벨링한다" if left else "labels 폴더가 없다. python 3_label_blobs.py로 라벨링을 시작한다")
    out = shot_counts("excluded")
    print(f"       제외 {sum(out.values())}개, 그 contour가 든 사진 {len(out)}장, D4에 쓸 사진 {len(shot_numbers()) - len(out)}장 / 전체 {len(shot_numbers())}장")


def class_counts():
    """클래스마다 contour 수. 제외한 contour가 든 사진은 D4 학습에서 통째로 빠지므로 세지 않는다."""
    out = set(shot_counts("excluded"))
    counts = {}
    for n in class_numbers():
        d = class_dir(n)
        counts[n] = sum(1 for f in d.glob("*.npz") if f.name.split("_")[0] not in out) if d else 0
    return counts


def lab5():
    print("실습 5. 점검")
    for n in class_numbers():
        d = class_dir(n)
        png = Path("review") / f"{d.name}.png" if d else None
        check(f"review/{d.name if d else n}.png", png is not None and png.exists(), todo="python 4_review_labels.py로 만든다")
    if any(Path("excluded").glob("*.npz")):
        check("review/excluded.png", Path("review/excluded.png").exists(), todo="python 4_review_labels.py로 만든다")
    for n, c in class_counts().items():
        enough = isinstance(TARGET_PER_CLASS, int) and c >= TARGET_PER_CLASS
        detail = f"{c}개 (D4에 쓸 사진 기준, 목표 {TARGET_PER_CLASS}개)"
        if not isinstance(TARGET_PER_CLASS, int):
            detail = "맨 위 TARGET_PER_CLASS에 칠판의 목표 개수를 넣는다"
        elif not enough:
            detail += f". {TARGET_PER_CLASS - c}개 모자란다. python 4_review_labels.py가 추가로 찍을 장수를 알려 준다"
        check(f"클래스 {n} 개수", enough, detail)
    diff = read_json(Path("review/label_diff.json"))
    ok = bool(diff) and diff.get("practice") is False and diff.get("n_common", 0) > 0 and diff.get("unresolved") == 0
    detail = f"같이 라벨링한 contour {diff.get('n_common')}개, 다른 contour {diff.get('n_diff')}개, 합의하지 않은 contour {diff.get('unresolved')}개" if diff else "python 5_compare_labels.py ../조원_D3를 실행한다 (조원 노트북의 code/D3를 복사해 온 폴더)"
    if diff and not ok:
        detail += ". review/label_diff.csv의 합의 칸을 모두 적고 python 5_compare_labels.py ../조원_D3 apply를 실행한다"
    check("review/label_diff.json (합의하지 않은 contour 0개)", ok, detail)


def lab6():
    print("실습 6. 데이터 통계")
    stats = read_json(Path("review/stats.json"))
    ok = bool(stats) and stats.get("practice") is False and stats.get("n", 0) > 0
    detail = f"contour {stats.get('n')}개, 치우침 {stats.get('imbalance')}, 적은 구역 {len(stats.get('few_zones') or [])}곳" if ok else ""
    check("review/stats.json", ok, detail, todo="6_data_stats.py의 빈칸 4곳을 채우고 python 6_data_stats.py를 실행한다")
    check("review/stats.png", Path("review/stats.png").exists(), todo="python 6_data_stats.py가 만든다")


if __name__ == "__main__":
    if not Path("submit.py").exists():
        raise SystemExit("터미널이 code/D3 폴더가 아닙니다. cd code/D3로 옮긴 뒤 다시 실행하세요.")
    morning()
    lab1()
    lab2()
    lab3()
    lab4()
    lab5()
    lab6()
    print("모두 통과" if not missing else f"남은 항목 {len(missing)}개")
