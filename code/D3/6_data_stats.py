"""D3 6_data_stats — 라벨링한 contour를 세어 개수, 자리, 각도, 높이가 한쪽으로 치우쳤는지 본다.

실행: python 6_data_stats.py
연습: python 6_data_stats.py sample   (captures/sample/labels를 읽고 결과를 captures/sample/review에 저장한다)
결과: review/stats.png (물체 자리 그림), review/stats.json
- 제외한 contour가 든 사진은 D4 학습에서 통째로 빠지므로 그 사진의 contour는 세지 않는다.
- 자리: 화면을 가로 3칸, 세로 3칸의 9구역으로 나눠 구역마다 물체 중심을 센다. 구역 번호는 왼쪽 위가 0, 오른쪽 위가 2, 오른쪽 아래가 8이다.
- 각도: 긴 변의 각도(−90°~90°)를 30° 칸 6개로 나눠 센다.
- 높이: 클래스마다 평균과 표준편차를 내고, 두 클래스의 분리도 d = 평균 차이 ÷ 표준편차를 구한다.
"""

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제 labels, review는 건드리지 않는다
WORK_DIR = Path("captures/sample") if PRACTICE else Path(".")  # labels, excluded, review 폴더가 있는 곳
CAP = Path("captures/sample") if PRACTICE else Path("captures")  # 찍은 사진이 있는 곳
ZONE_NAMES = ["왼쪽 위", "가운데 위", "오른쪽 위", "왼쪽", "가운데", "오른쪽", "왼쪽 아래", "가운데 아래", "오른쪽 아래"]
ZONE_FEW = 0.5  # 구역 물체 수가 평균의 이 비율보다 적으면 「적은 구역」으로 본다
D_MIN = 3.0  # 분리도 d가 이보다 작으면 높이만으로는 두 클래스를 가르기 어렵다 (발표자료의 d 표)
COLORS = [(40, 40, 220), (220, 120, 40), (40, 160, 40), (160, 40, 160), (40, 160, 200), (120, 120, 120)]  # 클래스 번호 순서 (BGR)


def zone_of(u: float, v: float, cols: int, rows: int) -> int:
    """물체 중심 (u, v)가 9구역 가운데 몇 번인가. u는 가로(열), v는 세로(행)다."""
    col = min(int(u * 3 // cols), 2)  # 0, 1, 2: 왼쪽, 가운데, 오른쪽
    row = min(int(v * 3 // rows), 2)  # 0, 1, 2: 위, 가운데, 아래
    # TODO(빈칸 1): 구역 번호. 한 줄에 3칸이므로 아래로 한 줄 내려갈 때마다 3이 커진다 (t07과 같은 줄).
    return row*3+col


def angle_bin(angle: float) -> int:
    """각도(−90°~90°)가 30° 칸 6개 가운데 몇 번인가. −90°는 0번, 0°는 3번이다."""
    # TODO(빈칸 2): 각도에 90을 더해 0~180으로 만들고 30으로 나눈 몫 (t08과 같은 식. t08의 a가 여기서는 angle이다).
    k = (angle+90)//30
    return int(k) % 6  # 각도가 소수라 몫도 3.0처럼 소수로 나온다. 정수로 바꾸고, 90°(몫 6)는 0번 칸으로 보낸다


def separation(a: list[float], b: list[float]) -> float:
    """두 클래스 높이의 분리도 d. 표준편차는 두 클래스의 것을 합쳐 쓴다."""
    sigma = math.sqrt((np.var(a) + np.var(b)) / 2)
    # TODO(빈칸 3): 평균 차이를 표준편차 sigma로 나눈다. 어느 쪽이 높든 d는 0보다 크다 (t09와 같은 줄).
    return np.abs((np.mean(a)-np.mean(b))/sigma) if sigma else math.inf


def load_blobs() -> dict[str, list[dict]]:
    """클래스 폴더마다 contour의 사진 번호, 중심, 각도, 높이를 읽는다. 제외한 contour가 든 사진은 뺀다."""
    label_dir = WORK_DIR / "labels"
    if not label_dir.is_dir():
        raise SystemExit(f"{label_dir.as_posix()} 폴더가 없습니다. 3_label_blobs.py{' sample을' if PRACTICE else '를'} 먼저 실행하세요.")
    out = {p.name.split("_")[0] for p in (WORK_DIR / "excluded").glob("*.npz")}
    blobs = {}
    for d in sorted(p for p in label_dir.iterdir() if p.is_dir()):
        rows = []
        for f in sorted(d.glob("*.npz")):
            if f.name.split("_")[0] in out:
                continue
            with np.load(f) as z:
                rows.append({"shot": int(z["shot"]), "u": float(z["u"]), "v": float(z["v"]), "angle": float(z["angle"]), "height": float(z["height_mm"])})
        blobs[d.name] = rows
    if not any(blobs.values()):
        raise SystemExit("라벨링한 contour가 없습니다. 3_label_blobs.py로 라벨링을 먼저 하세요.")
    return blobs


def image_size() -> tuple[int, int]:
    shots = sorted(CAP.glob("color_*.png"))
    if not shots:
        raise SystemExit(f"{CAP.as_posix()}에 color_*.png가 없습니다. code/D3 폴더에서 실행했는지 보세요.")
    rows, cols = cv2.imread(str(shots[0])).shape[:2]
    return cols, rows


def draw(blobs: dict[str, list[dict]], zones: list[int], cols: int, rows: int) -> np.ndarray:
    """물체 중심을 클래스 색 점으로 찍고 구역 선과 구역마다 개수를 그린다. 글자는 영어와 숫자만 그려진다."""
    scale = 640 / cols
    w, h = 640, int(rows * scale)
    img = np.full((h, w, 3), 255, np.uint8)
    for i in (1, 2):
        cv2.line(img, (w * i // 3, 0), (w * i // 3, h), (180, 180, 180), 1)
        cv2.line(img, (0, h * i // 3), (w, h * i // 3), (180, 180, 180), 1)
    for k, rows_ in enumerate(blobs.values()):
        for b in rows_:
            cv2.circle(img, (int(b["u"] * scale), int(b["v"] * scale)), 5, COLORS[k % len(COLORS)], -1)
    for z, n in enumerate(zones):
        cv2.putText(img, str(n), (w * (z % 3) // 3 + 8, h * (z // 3) // 3 + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    for k, name in enumerate(blobs):
        cv2.putText(img, f"class {name.split('_')[0]}", (w - 100, 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[k % len(COLORS)], 2)
    return img


def main() -> None:
    if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
        raise SystemExit("6_data_stats.py에 빈칸이 남았습니다. 빈칸을 모두 채운 뒤 다시 실행하세요.")
    blobs = load_blobs()
    cols, rows = image_size()
    everything = [b for rows_ in blobs.values() for b in rows_]

    counts = {name: len(rows_) for name, rows_ in blobs.items()}
    print(f"D4에 쓸 contour {len(everything)}개 (사진 {len({b['shot'] for b in everything})}장)")
    print("1. 클래스마다 개수:", ", ".join(f"{n} {c}개" for n, c in counts.items()))
    # TODO(빈칸 4): 치우침 = 가장 많은 클래스의 개수 ÷ 가장 적은 클래스의 개수. 1이면 고르다 (t10과 같은 줄).
    imbalance = max(counts.values())/min(counts.values()) if min(counts.values()) else math.inf
    print(f"   치우침(가장 많은 ÷ 가장 적은): {imbalance:.2f}")

    zones = [0] * 9
    for b in everything:
        zones[zone_of(b["u"], b["v"], cols, rows)] += 1
    mean = len(everything) / 9
    few = [ZONE_NAMES[z] for z, n in enumerate(zones) if n < mean * ZONE_FEW]
    print(f"2. 구역마다 물체 수 (화면 {cols}×{rows}를 3×3으로, 구역 평균 {mean:.1f}개)")
    for r in range(3):
        print("   " + "".join(f"{n:5d}" for n in zones[r * 3 : r * 3 + 3]))
    print("   적은 구역 (평균의 절반 아래):", ", ".join(few) if few else "없음")

    print("3. 각도 30° 칸마다 물체 수 (−90°부터). 둥근 물체는 긴 변이 없어 각도가 한 칸에 몰린다. 빈 칸으로 보지 않는다")
    bins_by_class = {}
    for name, rows_ in blobs.items():
        bins = [0] * 6
        for b in rows_:
            bins[angle_bin(b["angle"])] += 1
        bins_by_class[name] = bins
        empty = [f"{-90 + 30 * i}~{-60 + 30 * i}°" for i, n in enumerate(bins) if n == 0]
        print(f"   {name}: {bins}" + (f"  빈 칸: {', '.join(empty)}" if empty else ""))

    print("4. 높이 (mm)와 분리도 d")
    heights = {name: [b["height"] for b in rows_] for name, rows_ in blobs.items() if rows_}
    for name, hs in heights.items():
        print(f"   {name}: 평균 {np.mean(hs):.1f}, 표준편차 {np.std(hs):.2f}, 가장 낮은 값 {min(hs):.1f}, 가장 높은 값 {max(hs):.1f}")
    pairs = {}
    for a, b in combinations(heights, 2):
        d = separation(heights[a], heights[b])
        pairs[f"{a} / {b}"] = None if math.isinf(d) else round(d, 2)
        note = f"  d가 {D_MIN:g}보다 작다. 높이만으로는 못 가르니 색이나 모양으로 구별해야 한다" if d < D_MIN else ""
        print(f"   {a} / {b}: d = {d:.1f}{note}")

    out_dir = WORK_DIR / "review"
    out_dir.mkdir(exist_ok=True)
    cv2.imencode(".png", draw(blobs, zones, cols, rows))[1].tofile(out_dir / "stats.png")  # cv2.imwrite는 한글 경로에 저장하지 못한다
    result = {"practice": PRACTICE, "n": len(everything), "counts": counts, "imbalance": None if math.isinf(imbalance) else round(imbalance, 3), "zones": zones, "few_zones": few, "angle_bins": bins_by_class, "separation": pairs}
    (out_dir / "stats.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {(out_dir / 'stats.png').as_posix()}, {(out_dir / 'stats.json').as_posix()}")
    print("더 찍을 때: 적은 구역에 물체를 놓고, 빈 각도 칸의 방향으로 돌리고, 가장 적은 클래스의 물체가 든 사진을 더 찍는다.")


if __name__ == "__main__":
    main()
