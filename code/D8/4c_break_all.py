"""D8 실습 4 더 해 보기 — 실습 4의 망가뜨리기를 연습 파일로 한꺼번에 하고, 어느 단계가 잡았는지(또는 못 잡았는지) 표로 보인다.

실행: python 4c_break_all.py     (연습 파일 노트북에서만. 2_run_all.py를 8번 돌려 1~2분쯤 걸린다. torch와 model.pt가 필요하다)
- 순서: 정상 실행 → 멈추는 실패 3가지(TARGET = 9, T_base_cam 이름 바꾸기, 놓을 곳 Y = -400) → 멈추지 않는 실패 4가지 → 모두 되돌리고 정상 실행 한 번 더
- 바꾸는 파일은 ../D5/2_pick_target.py, ../D6/T_base_cam.json, ../D6/offset.json, ../D7/place.json, 1_pick_place.py뿐이다. 실행마다 원래 내용으로 되돌린다(예외나 Ctrl+C로 끊겨도 finally에서)
- `2_run_all.py real`(실습 4 표의 4행)은 하지 않는다. 연습 노트북에서 실습실 모드 줄을 run_log.csv에 남기고 카메라를 건드리기 때문이다
- 실행 중 run_log.csv, captures/pick_place_log.csv, ../D6/base_target.json, ../D6/captures/base_log.csv, ../D5/captures/sample의 파일이 바뀐다. 끝나면(끊겨도) 실행 전 내용으로 되돌려 submit.py 실습 4 항목을 채우지 않는다. 표는 실행 중 얻은 결과로만 낸다
- 연습 파일(practice true)이 아니면 아무것도 바꾸지 않고 멈춘다. captures/break_all.csv에 표를 저장한다
"""

import csv
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

D5, D6, D7 = Path("../D5"), Path("../D6"), Path("../D7")
PICK_TARGET = D5 / "2_pick_target.py"
T_CAM, T_CAM_X = D6 / "T_base_cam.json", D6 / "T_base_cam_x.json"
OFFSET, PLACE, PICK = D6 / "offset.json", D7 / "place.json", Path("1_pick_place.py")
TOUCHED = (PICK_TARGET, T_CAM, OFFSET, PLACE, PICK)  # 바꾸는 파일 전부. 실행 전에 내용을 저장하고 실행마다 되돌린다
CYLINDER = 2  # 연습 model.pt의 원통 클래스 번호 (README 실습 2의 클래스 {1: 상자, 2: 원통, 3: 판})
OUT = Path("captures/break_all.csv")
LOG, PICK_LOG = Path("run_log.csv"), Path("captures/pick_place_log.csv")
STOP_RE = re.compile(r"^(\d)단계 (\S+)에서 멈췄습니다: (.*)$", re.MULTILINE)


def set_target(n: int) -> None:
    text = PICK_TARGET.read_bytes().decode("utf-8")
    new, count = re.subn(r"^TARGET = \d+", f"TARGET = {n}", text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit("2_pick_target.py에서 「TARGET = 숫자」 줄을 찾지 못했습니다.")
    PICK_TARGET.write_bytes(new.encode("utf-8"))


def rename_cam() -> None:
    T_CAM_X.unlink(missing_ok=True)  # 있던 파일이면 snapshot에 내용이 있어 되돌릴 때 복원된다
    os.replace(T_CAM, T_CAM_X)


def edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def flip_offset(data: dict) -> None:
    data["dx_mm"], data["dy_mm"] = -data["dx_mm"], -data["dy_mm"]


def single_far_place(data: dict) -> None:
    data.pop("by_class", None)  # by_class가 있으면 클래스 자리가 먼저 쓰여 y_mm가 안 쓰인다
    data["y_mm"] = -400.0


def typo_cylinder(data: dict) -> None:
    data["by_class"]["원통x"] = data["by_class"].pop("원통")


def swap_do() -> None:
    text = PICK.read_bytes().decode("utf-8")
    text = re.sub(r"^GRIP_AT = \d+", "GRIP_AT = 3", text, count=1, flags=re.MULTILINE)
    text = re.sub(r"^RELEASE_AT = \d+", "RELEASE_AT = 2", text, count=1, flags=re.MULTILINE)
    PICK.write_bytes(text.encode("utf-8"))


SAMPLE = D5 / "captures/sample"
BASE_LOG = D6 / "captures/base_log.csv"  # 2_to_base.py가 실행마다 줄을 더한다
NEW_DIRS = (SAMPLE, SAMPLE.parent, PICK_LOG.parent, BASE_LOG.parent)  # 실행 중 새로 생길 수 있는 폴더. 실행 전에 없던 것만 끝에 비어 있으면 지운다


def sample_files() -> list[Path]:
    return [p for p in SAMPLE.rglob("*") if p.is_file()] if SAMPLE.is_dir() else []


def records() -> list[Path]:
    """실행하면 2_run_all.py가 쓰거나 바꾸는 기록·중간 결과(파일만). 실행 전 내용으로 되돌린다."""
    return [LOG, PICK_LOG, BASE_LOG, D6 / "base_target.json", *sample_files()]


def restore(snapshot: dict[Path, bytes | None], final: bool = False, dirs_before: frozenset[Path] = frozenset()) -> None:
    """snapshot의 파일을 실행 전 내용으로. None이면 실행 전에 없던 파일이라 지운다. final이면 실행 중 새로 생긴 샘플 파일과 빈 새 폴더도 지운다."""
    for path, data in snapshot.items():
        if data is None:
            path.unlink(missing_ok=True)
        else:
            path.write_bytes(data)
    if final:
        for path in sample_files():
            if path not in snapshot:
                path.unlink()
        for d in sorted(NEW_DIRS, key=lambda d: len(d.parts), reverse=True):
            if d not in dirs_before and d.is_dir():
                for sub in sorted((x for x in d.rglob("*") if x.is_dir()), reverse=True):
                    if not any(sub.iterdir()):
                        sub.rmdir()
                if not any(d.iterdir()):
                    d.rmdir()


def run(args: list[str]) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, *args], check=False, capture_output=True, text=True, encoding="utf-8", env=env, timeout=240, stdin=subprocess.DEVNULL)
    return proc.stdout + proc.stderr


def verdict(out: str) -> str:
    """실행 출력에서 어느 단계가 잡았는지. 4단계 완주나 1_pick_place.py 완주면 멈추지 않은 것."""
    m = STOP_RE.search(out)
    if m:
        return f"{m.group(1)}단계 {m.group(2)}에서 멈춤: {re.split(r'(?<=다)[.] ', m.group(3))[0]}"
    if "4단계 완주" in out or "완주: 경유점 6개" in out:
        return "멈추지 않음 (완주)"
    return "알 수 없음: " + (out.strip().splitlines() or ["출력 없음"])[-1][:50]


def evidence(out: str, *starts: str) -> str:
    return next((line for line in out.splitlines() if line.startswith(starts)), "")


def cases() -> list[tuple[str, str, Callable[[], object], list[str], tuple[str, ...]]]:
    """(이름, 종류, 파일을 바꾸는 함수, 실행 인자, 근거로 보일 줄 시작). 종류 stop은 멈춰야 하고 silent는 멈추지 않는다."""
    run0, pick = ["2_run_all.py", "0"], ["1_pick_place.py"]
    return [
        ("TARGET = 9", "stop", lambda: set_target(9), run0, ()),
        ("T_base_cam.json 이름 바꾸기", "stop", rename_cam, run0, ()),
        ("place.json y_mm = -400", "stop", lambda: edit_json(PLACE, single_far_place), run0, ()),
        ("오프셋 부호 뒤집기", "silent", lambda: edit_json(OFFSET, flip_offset), run0, ("오프셋 적용",)),
        ("by_class 원통 → 원통x", "silent", lambda: (edit_json(PLACE, typo_cylinder), set_target(CYLINDER)), run0, ("경고", "분류:")),
        ("GRIP_AT 3, RELEASE_AT 2", "silent", swap_do, pick, ("완주:",)),
        ("2단계 멈춘 뒤 1_pick_place.py만", "silent", lambda: set_target(9), run0, ()),  # 아래 main이 이어서 pick을 한 번 더 실행한다
    ]


def main() -> None:
    if not Path("4c_break_all.py").exists():
        raise SystemExit("터미널이 code/D8 폴더가 아닙니다. cd code/D8로 옮긴 뒤 다시 실행하세요.")
    for path in (D6 / "robot.json", PLACE, OFFSET):
        if not path.exists() or json.loads(path.read_text(encoding="utf-8")).get("practice") is not True:
            raise SystemExit(f"{path.as_posix()}가 없거나 연습 파일이 아닙니다. 이 스크립트는 연습 파일로만 돌립니다. 아무것도 바꾸지 않았습니다.")
    if "원통" not in json.loads(PLACE.read_text(encoding="utf-8")).get("by_class", {}):
        raise SystemExit("place.json by_class에 「원통」이 없습니다. python 3_sort_spots.py를 먼저 실행하세요. 아무것도 바꾸지 않았습니다.")
    snapshot = {p: p.read_bytes() if p.is_file() else None for p in (*TOUCHED, T_CAM_X, *records())}  # None은 실행 전에 없던 파일. T_CAM_X는 이름을 바꿀 때 덮어쓰이므로 있던 것도 저장한다
    dirs_before = frozenset(d for d in NEW_DIRS if d.is_dir())
    per_case = {p: snapshot[p] for p in (*TOUCHED, T_CAM_X)}
    rows = []
    after = ""
    try:
        print("정상 실행 (기준)")
        base = verdict(run(["2_run_all.py", "0"]))
        if base != "멈추지 않음 (완주)":
            raise SystemExit(f"망가뜨리지 않은 실행이 완주하지 않았습니다: {base}\n연습 장면 0이 끝까지 도는지 python 2_run_all.py로 먼저 확인하세요. 기록과 파일은 원래대로 되돌렸습니다.")
        for name, kind, change, args, keys in cases():
            try:
                change()
                out = run(args)
                if name.startswith("2단계 멈춘 뒤"):
                    first = verdict(out)
                    out = run(["1_pick_place.py"])
                    keys = ("완주:",)
                    name += f" (앞 실행: {first.split(':')[0]})"
            finally:
                restore(per_case)
            result = verdict(out)
            caught = not result.startswith("멈추지 않음")
            ok = caught if kind == "stop" else not caught
            rows.append({"case": name, "kind": kind, "result": result, "evidence": evidence(out, *keys) if keys else "", "as_expected": "예" if ok else "아니오"})
            print(f"{name}: {result}")
        after = verdict(run(["2_run_all.py", "0"]))
    finally:  # 중간에 끊겨도 값 파일 5개와 기록 파일을 실행 전 내용으로
        restore(snapshot, final=True, dirs_before=dirs_before)
    print(f"\n되돌린 뒤 정상 실행: {after}")
    print("\n종류  망가뜨린 것                                     결과")
    for r in rows:
        print(f"{'멈춤' if r['kind'] == 'stop' else '완주'}  {r['case']}  →  {r['result']}" + (f"\n        근거 줄: {r['evidence']}" if r["evidence"] else ""))
    print(f"\n멈춰야 하는 것 중 멈춘 것: {sum(r['kind'] == 'stop' and r['as_expected'] == '예' for r in rows)}/{sum(r['kind'] == 'stop' for r in rows)}")
    print(f"완주해 버린 것: {sum(r['kind'] == 'silent' and r['as_expected'] == '예' for r in rows)}/{sum(r['kind'] == 'silent' for r in rows)}  (멈추지 않는 실패. 기록은 되돌렸으니 손으로 만든 줄은 python 4b_failure_table.py로 본다)")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {OUT.as_posix()}")
    if after != "멈추지 않음 (완주)":
        raise SystemExit("되돌린 뒤 정상 실행이 완주하지 않았습니다. 위 파일 5개가 원래 값인지 열어 보세요.")


if __name__ == "__main__":
    main()
