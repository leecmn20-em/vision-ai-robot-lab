"""D4 제출 확인 — 오늘 낼 파일이 있는지 보고, 파일에서 읽은 값을 요약한다.

실행: python submit.py
- 오늘은 직접 넣을 값이 없다. 모든 값은 스크립트가 저장한 파일과 scene_notes.txt, d4_summary.txt에서 읽는다.
- 연습(명령 끝에 sample)의 결과는 sample 폴더에만 생기고 세지 않는다. 연습이 아닌 명령으로 다시 만든다.
- 실습마다 항목이 「통과」인지 본다. 마지막 줄이 「모두 통과」면 강사에게 보여 준다.
"""

import csv
import json
import re
from pathlib import Path

GPU_MEMORY_MIN_MIB = 8000  # 제공 코드를 시험한 GPU 메모리. 이보다 작으면 BATCH를 강사에게 묻는다
EPOCHS = 10  # 2_train_maskrcnn.py의 EPOCHS. 고치지 않는다
THRESHOLDS = ["0.3", "0.5", "0.9"]
missing = []


def check(label, ok, detail="", fail="없음", passed="통과"):
    """항목 하나를 출력하고, 통과가 아니면 남은 항목에 넣는다."""
    print(f"  {passed if ok else fail}  {label}{'  ' + detail if detail else ''}")
    if not ok:
        missing.append(label)


def read_text(path):
    """파일 내용을 문자열로 읽는다. 없거나 못 읽으면 빈 문자열. 파워셸의 > 로 저장한 UTF-16 파일도 읽는다."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return ""
    return raw.decode("utf-16", errors="replace") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", errors="replace")


def read_csv(path):
    """csv를 줄마다 딕셔너리로 읽는다. 없거나 못 읽으면 빈 목록."""
    try:
        with Path(path).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def read_json(path):
    """json을 딕셔너리로 읽는다. 없거나 깨졌으면 빈 딕셔너리."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def hint(ok, text):
    """통과가 아닐 때만 붙일 설명."""
    return "" if ok else text


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sample_note(path):
    """path가 sample 폴더에만 있으면 연습 결과라 세지 않는다는 말."""
    return "연습(sample 폴더)에만 있다. 연습 결과는 세지 않는다. " if (Path("sample") / path).exists() else ""


def todo(path, command):
    """파일이 없거나 못 읽을 때 붙일 설명: 어떤 명령이 만드는지. sample 폴더에만 있으면 세지 않는다는 말을 앞에 붙인다."""
    if Path(path).exists():
        return f"읽을 수 없다. {command}로 다시 만든다"
    return f"{sample_note(path)}{command}로 만든다"


def pair_pattern():
    """클래스 두 개(번호나 dataset/classes.json의 이름)가 이 순서로 나오는 정규식."""
    names = [re.escape(n) for n in read_json("dataset/classes.json").values() if isinstance(n, str)]
    one = "(?:" + "|".join(["[1-9]", *names]) + ")"
    return rf"{one}.*{one}"


def check_note(label, task, need=None):
    """scene_notes.txt에 「label: 답」 줄이 있고 답이 있는지 본다. need=(정규식, 설명)이면 답에 그 내용이 있어야 한다."""
    found = None
    for line in read_text("scene_notes.txt").splitlines():
        m = re.match(rf"\s*{re.escape(label)}\s*[:：]\s*(\S.*)", line)
        if m:
            found = m[1].strip()
    ok = found is not None and (need is None or re.search(need[0], found) is not None)
    if found is None:
        detail = f"scene_notes.txt에 `{label}: 답` 한 줄을 적는다 ({task}). 파일이 없으면 code/D4에 새로 만든다"
    elif ok:
        detail = found[:40] + ("…" if len(found) > 40 else "")
    else:
        detail = f"답에 빠진 것: {need[1]}. `{label}: 답` 줄을 고쳐 적는다 ({task})"
    check(f"scene_notes.txt 「{label}」 줄", ok, detail, "없음" if found is None else "범위 밖")


def check_experiment(name, key, value, command):
    """exp/<name>/result.json이 있고 조건 key(value)로 돌린 결과인지 본다. 네 수를 한 줄로 보여 준다."""
    rel = f"exp/{name}/result.json"
    info = read_json(rel)
    options = info.get("options") if isinstance(info.get("options"), dict) else {}
    keys = ("train_photos", "correct", "confused", "missed", "false")
    if not all(k in info for k in keys):
        detail = todo(rel, f"python 4_experiment.py {command}") if not info else f"읽을 수 없다. python 4_experiment.py {command}로 다시 만든다"
        check(f"exp/{name}/result.json", False, detail)
        return
    same = key in options and (value is None or options[key] == value)
    detail = f"학습용 {info['train_photos']}장, 정검출 {info['correct']}, 오분류 {info['confused']}, 미검출 {info['missed']}, 오검출 {info['false']}"
    if not same:
        detail = f"조건이 {key}가 아니다. python 4_experiment.py {command}로 다시 만든다"
    check(f"exp/{name}/result.json (조건 {key})", same, detail, "범위 밖")


def read_summary(folder):
    """folder/summary.txt에서 네 수와 정답 물체 수, 마스크 평균 IoU를 읽는다. 없거나 형식이 다르면 None."""
    path = Path(folder) / "summary.txt"
    if not path.exists():
        return None
    text = read_text(path)
    counts = re.search(r"정검출 (\d+), 오분류 (\d+), 미검출 (\d+), 오검출 (\d+)", text)
    truth = re.search(r"정답 물체 (\d+)개", text)
    iou = re.search(r"평균 IoU ([0-9.]+)", text)
    if not (counts and truth):
        return None
    correct, confused, missed, false = (int(x) for x in counts.groups())
    mean_iou = float(iou[1]) if iou else None
    return {"correct": correct, "confused": confused, "missed": missed, "false": false, "truth": int(truth[1]), "iou": mean_iou}


def ratio(num, den):
    return f"{num / den:.2f}" if den else "—"


def summary_ok(s):
    consistent = s["correct"] + s["confused"] + s["missed"] == s["truth"]
    return consistent and (s["iou"] is None or 0 <= s["iou"] <= 1)


def baseline_folder():
    """실습 4의 결과 폴더. 실습 5에서 이름을 바꿨으면 results_0.5."""
    for name in ("results", "results_0.5"):
        if (Path(name) / "summary.txt").exists():
            return Path(name)
    return None


def lab1():
    print("실습 1")
    text = read_text("gpu_check.txt")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    has_smi = re.search(r"CUDA (UMD )?Version", text) is not None
    check("gpu_check.txt (nvidia-smi 출력)", has_smi, "" if has_smi else (todo("gpu_check.txt", "nvidia-smi > gpu_check.txt") if not text else "nvidia-smi 출력이 아니다. nvidia-smi > gpu_check.txt로 다시 저장한다"))
    torch_line = lines[-1] if lines else ""
    ok = torch_line.endswith("True")
    if ok:
        detail = torch_line
    elif torch_line.endswith("False"):
        detail = f"{torch_line}. CPU판 torch가 깔렸다. README 「잘 안 될 때」 첫 줄대로 다시 설치한다"
    else:
        detail = 'python -c "import torch; print(torch.__version__, torch.cuda.is_available())" >> gpu_check.txt로 덧붙인다'
    check("확인 명령 출력이 True로 끝난다", ok, detail, "범위 밖" if torch_line.endswith("False") else "없음")
    memory = re.search(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", text)
    if memory:
        used, total = int(memory[1]), int(memory[2])
        note = "BATCH 2로 시작해도 된다" if total >= GPU_MEMORY_MIN_MIB else "강사에게 BATCH를 묻는다"
        print(f"      GPU 메모리: 쓰는 양 {used} MiB / 전체 {total} MiB ({GPU_MEMORY_MIN_MIB} MiB 기준: {note})")
    check_note("실습 1 GPU", "실물 측정: 우리 노트북 GPU", (r"\d.*(예|아니오)", "메모리 숫자와 예/아니오"))


def check_export_report():
    report = read_json("dataset/export_report.json")
    keys = ("train_photos", "val_photos", "classes", "skipped", "split")
    ok = all(k in report for k in keys) and isinstance(report["classes"], dict) and isinstance(report["split"], dict)
    detail = "" if ok else (todo("dataset/export_report.json", "python 1_export_dataset.py") if not report else "읽을 수 없다. python 1_export_dataset.py를 다시 실행한다")
    check("dataset/export_report.json", ok, detail)
    if not ok:
        return
    train, val = report["train_photos"], report["val_photos"]
    enough = train >= 1 and val >= 1
    check("학습용과 검증용 사진이 모두 1장 이상", enough, f"학습 {train}장, 검증용 {val}장" + hint(enough, ". 1장 미만이면 D3 사진을 더 찍는다"), "범위 밖")
    method = report["split"].get("method")
    check("나누기 방식이 묶음(group)", method == "group", f"방식 {method}" + hint(method == "group", ". python 1_export_dataset.py를 다시 실행한다"), "범위 밖")
    for k, c in report["classes"].items():
        ok = c.get("train", 0) >= 1 and c.get("val", 0) >= 1
        check(f"클래스 {k} {c.get('name')}: 학습용과 검증용 1개 이상", ok, f"학습 {c.get('train')}개, 검증용 {c.get('val')}개" + hint(ok, ". 검증용이 0개인 클래스는 평가할 수 없으니 강사에게 알린다"), "범위 밖")
    skipped = report["skipped"] if isinstance(report["skipped"], list) else []
    print(f"      뺀 사진 {len(skipped)}장")
    for s in skipped:
        print(f"      {s.get('shot')}: {s.get('reason')}")


def check_hmin_sweep():
    rows = read_csv("hmin_sweep.csv")
    good = [r for r in rows if number(r.get("h_min")) is not None and r.get("match") == r.get("total")]
    if not rows:
        check("hmin_sweep.csv", False, todo("hmin_sweep.csv", "python 1b_hmin_sweep.py"))
        return
    values = [number(r["h_min"]) for r in good]
    detail = f"모든 사진이 맞는 H_MIN {min(values):g} ~ {max(values):g} mm" if values else "모든 사진이 맞는 H_MIN이 없다. README 실습 2 「실물 측정: H_MIN 다시 정하기」의 참고를 본다"
    check("hmin_sweep.csv", True, detail)


def lab2():
    print("실습 2")
    check_export_report()
    check_hmin_sweep()
    check_note("실습 2 뺀 사진", "실물 측정: 뺀 사진 열어 보기", (r"s\d+", "사진 이름(s005 같은)"))
    check_note("실습 2 H_MIN", "실물 측정: H_MIN 다시 정하기", (r"\d", "범위·지금 값의 숫자"))


def lab3():
    print("실습 3")
    path = Path("model.pt")
    mb = path.stat().st_size / 1e6 if path.exists() else 0
    detail = f"{mb:.0f} MB" if mb >= 1 else (todo("model.pt", "python 2_train_maskrcnn.py") if not path.exists() else "1 MB보다 작다. python 2_train_maskrcnn.py가 끝까지 돌았는지 본다")
    check("model.pt (1 MB 이상)", mb >= 1, detail, "없음" if not path.exists() else "범위 밖")
    rows = read_csv("train_log.csv")
    losses = [number(r.get("loss")) for r in rows]
    seconds = [number(r.get("seconds")) or 0 for r in rows]
    ok = len(rows) == EPOCHS and all(x is not None and x > 0 for x in losses)
    if ok:
        detail = f"{len(rows)}바퀴"
    elif rows:
        detail = f"{len(rows)}바퀴만 있다. 학습이 아직 돌고 있거나 중간에 멈췄다. python 2_train_maskrcnn.py가 끝까지 도는지 본다"
    else:
        detail = todo("train_log.csv", "python 2_train_maskrcnn.py")
    check(f"train_log.csv ({EPOCHS}바퀴, 손실 > 0)", ok, detail, "범위 밖" if rows else "없음")
    good = [x for x in losses if x is not None]
    if good:
        print(f"      바퀴마다 손실: {', '.join(f'{x:.3f}' for x in good)}")
        print(f"      1→{len(good)}바퀴 {100 * (1 - good[-1] / good[0]):.0f}% 줄었다, 학습 {sum(seconds) / 60:.1f}분")
    check_experiment("half", "fraction", None, "half fraction=0.5")
    check_experiment("rgb", "rgbswap", True, "rgb rgbswap")
    last = {}
    for name, folder in (("기준", "."), ("half", "exp/half"), ("rgb", "exp/rgb")):
        logged = [number(r.get("loss")) for r in read_csv(Path(folder) / "train_log.csv")]
        if logged and logged[-1] is not None:
            last[name] = logged[-1]
    if len(last) == 3:
        print("      마지막 손실: " + ", ".join(f"{k} {v:.3f}" for k, v in last.items()))
    check_note("실습 3 짝", "실물 측정: 헷갈릴 클래스 짝", (pair_pattern(), "클래스 두 개(이름이나 번호)"))


def lab4():
    print("실습 4")
    source = Path("3_evaluate.py").read_text(encoding="utf-8", errors="replace") if Path("3_evaluate.py").exists() else ""
    filled = bool(source) and "____" not in source
    check("3_evaluate.py의 빈칸을 채웠다", filled, hint(filled, "3_evaluate.py의 `____`(iou() 안)를 t05의 식으로 채운다" if source else "3_evaluate.py가 없다. code/D4 폴더인지 본다"), "범위 밖" if source else "없음")
    folder = baseline_folder()
    label = "results/summary.txt (실습 5 뒤에는 results_0.5/summary.txt)"
    if folder is None:
        check(label, False, todo("results/summary.txt", "python 3_evaluate.py"))
        return
    s = read_summary(folder)
    good = s is not None and summary_ok(s)
    check(label, good, f"{folder.name} 폴더" if good else "읽을 수 없거나 정검출 + 오분류 + 미검출이 정답 물체 수와 다르다. python 3_evaluate.py를 다시 실행한다", "범위 밖")
    if s:
        print(f"      정검출 {s['correct']}, 오분류 {s['confused']}, 미검출 {s['missed']}, 오검출 {s['false']}, 마스크 평균 IoU {s['iou']}")
    has = bool(read_csv(folder / "cases.csv"))
    check(f"{folder.name}/cases.csv", has, hint(has, "python 3_evaluate.py를 다시 실행한다"))
    has = bool(read_text(folder / "per_class.txt").strip())
    check(f"{folder.name}/per_class.txt", has, hint(has, f"python 3b_per_class.py {folder.name}로 만든다"))
    has = bool(read_csv("error_cases.csv"))
    check("error_cases.csv", has, hint(has, "results 폴더 이름일 때 python 3b_per_class.py를 실행하면 만들어진다. 이미 있으면 덮어쓰지 않는다"))
    check_experiment("leak", "split", "leak", "leak split=leak")
    check_experiment("tv", "split", "trainval", "tv split=trainval")
    check_note("실습 4 틀린 검출", "실물 측정: 틀린 검출 실물 비교", (r"s\d+", "사진 이름(s014 같은)"))


def check_curve(found):
    rows = read_csv("score_curve.csv")
    check("score_curve.csv (문턱 19줄)", len(rows) == 19, (f"{len(rows)}줄" + hint(len(rows) == 19, ". python 5_score_curve.py를 다시 실행한다")) if rows else todo("score_curve.csv", "python 5_score_curve.py"), "범위 밖" if rows else "없음")
    if len(rows) != 19 or len(found) != 3:
        return
    by_t = {number(r.get("score_min")): r for r in rows}
    wrong = []
    for t, s in found.items():
        r = by_t.get(float(t), {})
        same = [number(r.get(k)) for k in ("correct", "confused", "missed", "false")] == [s["correct"], s["confused"], s["missed"], s["false"]]
        if not same:
            wrong.append(t)
    detail = "" if not wrong else f"{', '.join(wrong)} 줄이 results_<문턱>과 다르다. detector.py의 SCORE_MIN이나 model.pt가 실행 사이에 바뀌었다. 0.5로 되돌리고 python 5_score_curve.py를 다시 실행한다"
    check("score_curve.csv의 0.3·0.5·0.9 줄이 results_0.x와 같다", not wrong, detail, "범위 밖")


def check_compare():
    names = {line.split("\t")[0] for line in read_text("compare.txt").splitlines()[1:] if line.strip()}
    want = ["기준", "half", "rgb", "leak", "tv", "mis", "drop"]
    lack = [n for n in want if n not in names]
    detail = "" if not lack else (f"빠진 줄: {', '.join(lack)}. 그 실험을 4_experiment.py로 만든 뒤 python 6_compare.py를 다시 실행한다" if names else todo("compare.txt", "python 6_compare.py"))
    check("compare.txt (기준과 실험 6줄)", not lack, detail, "범위 밖" if names else "없음")


def check_text_file(path, command, label):
    text = read_text(path).strip()
    check(label, bool(text), text.splitlines()[0][:60] if text else todo(path, command))


def lab5():
    print("실습 5")
    found = {}
    for t in THRESHOLDS:
        s = read_summary(f"results_{t}")
        how = f"detector.py의 SCORE_MIN을 {t} 값으로 고쳐 python 3_evaluate.py를 실행하고, results 폴더 이름을 바꾼다 (mv results results_{t})"
        if t == "0.5":
            how = "실습 4가 만든 results 폴더 이름을 바꾼다 (mv results results_0.5). 폴더가 없으면 python 3_evaluate.py를 먼저 실행한다"
        detail = "" if s is not None and summary_ok(s) else (sample_note(f"results_{t}/summary.txt") + how if s is None else "읽을 수 없거나 정검출 + 오분류 + 미검출이 정답 물체 수와 다르다")
        check(f"results_{t}/summary.txt", s is not None and summary_ok(s), detail, "없음" if s is None else "범위 밖")
        if s:
            found[t] = s
    if len(found) == 3:
        same = len({s["truth"] for s in found.values()}) == 1
        check("세 문턱의 정답 물체 수가 같다", same, hint(same, "model.pt나 dataset이 문턱 사이에 바뀌었다. 같은 model.pt로 세 폴더를 다시 만든다"), "범위 밖")
    source = Path("detector.py").read_text(encoding="utf-8", errors="replace") if Path("detector.py").exists() else ""
    back = re.search(r"^SCORE_MIN = 0\.5\b", source, re.MULTILINE) is not None
    swept = "0.3" in found and "0.9" in found
    detail = hint(back, "detector.py의 `SCORE_MIN =` 줄을 0.5로 고친다") or hint(swept, "results_0.3과 results_0.9를 만든 뒤 SCORE_MIN을 0.5로 되돌린다")
    check("detector.py의 SCORE_MIN을 0.5로 되돌렸다", back and swept, detail, "범위 밖" if not back else "없음")
    check_note("실습 5 문턱", "실물 측정: 정밀도와 재현율", (r"s\d+", "사진 이름(s014 같은)"))
    check_curve(found)
    check_text_file("score_pick.txt", "python 5_score_curve.py target=번호", "score_pick.txt (고른 SCORE_MIN)")
    check_text_file("detect_time.txt", "python 5_score_curve.py", "detect_time.txt (사진 한 장 추론 시간)")
    check_note("실습 5 목표", "실물 측정: 목표 클래스의 문턱 정하기", (r"0\.\d", "SCORE_MIN 값(0.8 같은)"))
    check_experiment("mis", "mislabel", None, "mis mislabel=0.2")
    check_experiment("drop", "drop", None, "drop drop=번호")
    check_compare()
    check_note("실습 5 실험", "표를 보고 실험마다 한 줄", (r"\d", "표에서 읽은 숫자"))
    check_note("실습 5 D5", "D5에서 조심할 것 한 줄")
    extra = read_summary("results_0.7")
    if extra:
        found["0.7"] = extra
    if found:
        print("      SCORE_MIN  정검출 오분류 미검출 오검출  정밀도 재현율")
    for t, s in sorted(found.items()):
        precision = ratio(s["correct"], s["correct"] + s["confused"] + s["false"])
        recall = ratio(s["correct"], s["correct"] + s["confused"] + s["missed"])
        print(f"      {t:>9}  {s['correct']:>5} {s['confused']:>5} {s['missed']:>5} {s['false']:>5}  {precision:>6} {recall:>6}")


def lab_a1():
    print("활동 A1")
    lines = [line.strip() for line in read_text("d4_summary.txt").splitlines() if line.strip()]
    plain = [i for i, line in enumerate(lines, 1) if not re.search(r"\d", line)]
    ok = len(lines) >= 3 and not plain
    if ok:
        detail = f"{len(lines)}줄"
    elif not lines:
        detail = "d4_summary.txt에 세 줄(틀린 검출, 가장 떨어진 실험, 목표 클래스와 SCORE_MIN)을 적는다"
    elif len(lines) < 3:
        detail = f"{len(lines)}줄뿐이다. 세 줄을 적는다"
    else:
        detail = f"{', '.join(str(i) for i in plain)}번째 줄에 숫자가 없다. 실습에서 센 숫자를 넣는다"
    check("d4_summary.txt (세 줄, 줄마다 숫자 하나 이상)", ok, detail, "범위 밖" if lines else "없음")


EXTRAS = [  # (실습, 만들어지는 파일이나 폴더, 만드는 명령). 「모두 통과」에는 넣지 않는다
    ("실습 2", "dataset_view.png", "python 1c_view_dataset.py"),
    ("실습 3", "one_step.txt", "python 2a_one_step.py"),
    ("실습 3", "excluded_results", "python 3d_excluded.py"),
    ("실습 3", "loss_curve.png", "python 2b_loss_plot.py"),
    ("실습 3", "exp/again/result.json", "python 4_experiment.py again seed=1"),
    ("실습 3", "val_log.csv", "python 2c_val_loss.py"),
    ("실습 3", "feature_maps.png", "python 2d_feature_maps.py"),
    ("실습 3", "rpn_proposals.png", "python 2e_rpn_proposals.py"),
    ("실습 3", "first_filters.png", "python 2f_first_filters.py"),
    ("실습 3", "weight_change.txt", "python 2g_weight_change.py"),
    ("실습 4", "iou_sweep.csv", "python 3e_iou_sweep.py"),
    ("실습 4", "data_curve.txt", "python 4b_data_curve.py"),
    ("실습 4", "mask_center.csv", "python 3c_mask_center.py"),
    ("실습 4", "mask_28.png", "python 3f_mask_28.py"),
    ("실습 4", "occlusion.png", "python 3g_occlusion.py"),
    ("실습 5", "shift_test.txt", "python 5b_shift_test.py"),
    ("실습 5", "class_probs.csv", "python 5c_class_probs.py"),
    ("실습 5", "stage_time.txt", "python 5d_stage_time.py"),
]


def extras():
    """더 해 보는 실습이 만든 파일이 있는지만 보여 준다. 없어도 남은 항목으로 세지 않는다."""
    print("더 해 보기 (「모두 통과」와 상관없다)")
    for lab, path, command in EXTRAS:
        p = Path(path)
        made = any(p.iterdir()) if p.is_dir() else p.exists()
        print(f"  {'있음' if made else '없음'}  {lab} {path}{'' if made else '  ' + command + '로 만든다'}")


if __name__ == "__main__":
    if not Path("submit.py").exists():
        raise SystemExit("터미널이 code/D4 폴더가 아닙니다. cd code/D4로 옮긴 뒤 다시 실행하세요.")
    lab1()
    lab2()
    lab3()
    lab4()
    lab5()
    lab_a1()
    extras()
    print("모두 통과" if not missing else f"남은 항목 {len(missing)}개")
