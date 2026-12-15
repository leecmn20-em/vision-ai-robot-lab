"""D3 실습 5 — 조원과 내가 같은 contour에 붙인 라벨을 견주어 다른 contour를 찾고, 다시 정한 클래스로 내 라벨을 고친다.
실행: python 5_compare_labels.py <조원 폴더>   (조원 폴더 = 조원 노트북의 code/D3를 복사해 온 폴더. 그 안의 labels, excluded 폴더를 읽는다)
정한 뒤: review/label_diff.csv의 합의 칸(다시 정한 클래스)에 클래스 폴더 이름(1_상자)이나 x를 적고 python 5_compare_labels.py <조원 폴더> apply
연습: python 5_compare_labels.py sample [apply]   (조원 라벨은 연습 라벨을 captures/sample/mate에 복사해 몇 개를 일부러 바꾼 것이다)
결과: review/label_diff.csv (다른 contour 목록), review/label_diff.json (개수, 일치율, 아직 합의하지 않은 수)
- 조원과 사진 번호와 contour 번호가 같아야 비교된다. captures 폴더를 복사해 같은 사진을 쓰고 2_crop_blobs.py를 같은 H_MIN으로 실행했는지 본다.
- 어느 쪽이 맞는지는 조원과 말로 정하지 않고 클래스 표와 제외 규칙대로 혼자 정해 합의 칸에 적는다. apply를 실행하면 내 npz 파일이 그 폴더로 옮겨진다. 조원도 같은 방식으로 자기 라벨을 고친다.
"""

import csv
import json
import shutil
import sys
from pathlib import Path

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제 labels, excluded, review는 건드리지 않는다
APPLY = len(sys.argv) > 2 and sys.argv[2] == "apply"
WORK_DIR = Path("captures/sample") if PRACTICE else Path(".")  # 내 labels, excluded, review 폴더가 있는 곳
MATE_DIR = WORK_DIR / "mate" if PRACTICE else Path(sys.argv[1]) if len(sys.argv) > 1 else None
OUT_DIR = WORK_DIR / "review"
FIELDS = ["파일", "내 라벨", "조원 라벨", "합의"]


def label_map(root: Path) -> dict[str, str]:
    """contour 파일 이름 → 붙은 라벨(클래스 폴더 이름, 제외는 x)."""
    found = {f.name: d.name for d in (root / "labels").glob("[0-9]*_*") for f in d.glob("*.npz")}
    found.update({f.name: "x" for f in (root / "excluded").glob("*.npz")})
    return found


def make_practice_mate() -> None:
    """연습용 조원 라벨: 내 연습 라벨을 복사하고, 라벨이 있는 contour 4개를 다음 클래스로 바꿔 둔다."""
    if MATE_DIR.exists():
        return
    shutil.copytree(WORK_DIR / "labels", MATE_DIR / "labels")
    shutil.copytree(WORK_DIR / "excluded", MATE_DIR / "excluded")
    folders = sorted(d for d in (MATE_DIR / "labels").iterdir() if d.is_dir())
    flips = [(f, i) for i, d in enumerate(folders) for f in sorted(d.glob("*.npz"))][3::9][:4]
    for f, i in flips:
        f.rename(folders[(i + 1) % len(folders)] / f.name)


def move_to(mine_root: Path, name: str, label: str) -> None:
    """내 contour 파일을 label 폴더(x는 excluded)로 옮긴다."""
    src = next((p for p in [*(mine_root / "labels").glob(f"[0-9]*_*/{name}"), mine_root / "excluded" / name] if p.exists()), None)
    dst_dir = mine_root / "excluded" if label == "x" else mine_root / "labels" / label
    if src is not None and src.parent != dst_dir:
        dst_dir.mkdir(parents=True, exist_ok=True)
        src.rename(dst_dir / name)


def kappa(mine: dict[str, str], mate: dict[str, str], common: list[str], po: float) -> float:
    """우연히 같을 확률 pe를 빼고 보정한 일치도 (설명 6)."""
    classes = {mine[n] for n in common} | {mate[n] for n in common}
    pe = sum((sum(mine[n] == c for n in common) / len(common)) * (sum(mate[n] == c for n in common) / len(common)) for c in classes)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def read_agreed(csv_path: Path) -> dict[str, str]:
    """label_diff.csv의 파일 이름 → 합의 칸. Excel에서 저장하면 글자 방식이 cp949로 바뀌므로 둘 다 읽어 본다."""
    for encoding in ("utf-8-sig", "cp949"):
        try:
            with csv_path.open(encoding=encoding, newline="") as f:
                return {r["파일"]: (r["합의"] or "").strip() for r in csv.DictReader(f)}
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"{csv_path.as_posix()}를 읽지 못했습니다. 메모장에서 열어 「다른 이름으로 저장」의 인코딩을 UTF-8로 고쳐 저장하세요.")


def main() -> None:
    if MATE_DIR is None:
        raise SystemExit("조원 폴더를 적으세요. 예: python 5_compare_labels.py ../조원_D3  (연습은 python 5_compare_labels.py sample)")
    if PRACTICE:
        if not (WORK_DIR / "labels").is_dir():
            raise SystemExit("captures/sample/labels가 없습니다. 연습 라벨(3_label_blobs.py sample)을 먼저 붙이세요.")
        make_practice_mate()
    if not (MATE_DIR / "labels").is_dir():
        raise SystemExit(f"{MATE_DIR.as_posix()}/labels 폴더가 없습니다. 조원 노트북의 code/D3를 복사해 온 폴더를 적었는지 보세요.")
    OUT_DIR.mkdir(exist_ok=True)
    csv_path = OUT_DIR / "label_diff.csv"
    agreed = read_agreed(csv_path) if csv_path.exists() else {}
    if APPLY:
        valid = {d.name for root in (WORK_DIR, MATE_DIR) for d in (root / "labels").glob("[0-9]*_*") if d.is_dir()} | {"x"}
        wrong = sorted({label for label in agreed.values() if label and label not in valid})
        if wrong:
            raise SystemExit(f"{csv_path.as_posix()}의 합의 칸에 없는 라벨이 있습니다: {', '.join(wrong)}. {', '.join(sorted(valid))} 중 하나를 글자 그대로 적으세요. 아무것도 옮기지 않았습니다.")
        for name, label in agreed.items():
            if label:
                move_to(WORK_DIR, name, label)

    mine, mate = label_map(WORK_DIR), label_map(MATE_DIR)
    common = sorted(set(mine) & set(mate))
    if not common:
        raise SystemExit("조원과 같은 contour 이름이 없습니다. 같은 captures로 2_crop_blobs.py를 실행했는지 보세요.")
    # TODO(빈칸): 두 사람이 붙인 라벨이 다른 contour의 이름만 모은다. 내 라벨은 mine[name], 조원 라벨은 mate[name]이다.
    differ = [name for name in common if ____]
    # TODO(빈칸): 일치율 po = 같게 붙인 수 ÷ 같이 라벨링한 contour 수 (t06과 같은 식. 다른 contour는 differ, 같이 라벨링한 contour는 common이다)
    po = ____
    classes = sorted(set(mine.values()) - {"x"})
    unresolved = [n for n in differ if agreed.get(n, "") == "" or agreed[n] != mine[n]]

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows([n, mine[n], mate[n], agreed.get(n, "")] for n in differ)
    (OUT_DIR / "label_diff.json").write_text(json.dumps({
        "practice": PRACTICE, "mate": MATE_DIR.as_posix(), "n_common": len(common), "n_only_mine": len(set(mine) - set(mate)),
        "n_only_mate": len(set(mate) - set(mine)), "n_diff": len(differ), "po": round(po, 4), "kappa": round(kappa(mine, mate, common, po), 4),
        "unresolved": len(unresolved), "applied": APPLY,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"같이 라벨링한 contour {len(common)}개 (나만 {len(set(mine) - set(mate))}개, 조원만 {len(set(mate) - set(mine))}개). 다른 contour {len(differ)}개, 일치율 po {po:.3f}, κ {kappa(mine, mate, common, po):.3f}")
    for n in differ[:30]:
        print(f"  {n}: 나 {mine[n]} / 조원 {mate[n]}" + (f" / 합의 {agreed[n]}" if agreed.get(n) else ""))
    if unresolved:
        print(f"합의 칸이 비었거나 내 라벨이 합의 칸과 다른 contour {len(unresolved)}개. {csv_path.as_posix()}의 합의 칸에 {', '.join(classes + ['x'])} 중 하나를 적고 apply로 다시 실행하세요.")
    else:
        print("다른 contour가 없거나 모두 합의 칸대로 고쳤습니다. 4_review_labels.py를 다시 실행해 개수를 보세요.")


if __name__ == "__main__":
    main()
