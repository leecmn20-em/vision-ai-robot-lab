"""D1 7_spatial_filter — 표면 평활화 Off로 찍은 depth 여러 장에 중앙값 필터를 걸어, 노이즈가 얼마나 줄고 물체 가장자리가 어떻게 되는지 본다.

실행: python 7_spatial_filter.py   (captures/exp_d의 depth 5장. 카메라 없이 된다. captures/exp_e가 있으면 카메라의 Strong 표면 평활화와도 비교한다)
연습: python 7_spatial_filter.py sample   (python 0_make_sample.py가 만든 captures/sample의 연습 영상 5장. Strong 비교는 없다)
결과: 노이즈 중앙값·95백분위 전후 출력, 물체 가장자리를 가로지르는 한 줄 depth 단면 그림 captures/spatial_filter.png, 수치 captures/spatial_filter.json
      연습이면 captures/sample/ 아래에 저장
- 필터: 장마다 cv2.medianBlur(창 5×5). 빈 픽셀은 0으로 채워 걸고 다시 빈 픽셀로 돌려놓는다.
- 빈칸 1은 t21_median_blur.py, 빈칸 2는 t17_nanstd.py와 같은 내용이다.
"""

import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 어느 t파일과 같은 줄인지는 이 파일 맨 위 설명에 있습니다.")

KSIZE = 3  # float32에는 3 또는 5만 된다. 키우면 노이즈가 더 줄지만 얇은 물체와 모서리가 더 사라진다
HALF = 60  # 단면 그림에 넣을 가장자리 양쪽 픽셀 수
warnings.simplefilter("ignore", RuntimeWarning)  # 모든 장이 빈 픽셀인 자리는 nanstd, nanmean이 경고를 낸다

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"
RAW_DIR = Path("captures/sample") if PRACTICE else Path("captures/exp_d")
STRONG_DIR = None if PRACTICE else Path("captures/exp_e")
OUT_DIR = Path("captures/sample") if PRACTICE else Path("captures")


def load(folder):
    """폴더의 depth_*.tiff를 (장, 세로, 가로) 배열로 읽는다. 0 이하는 빈 픽셀(NaN)로 본다."""
    files = sorted(folder.glob("depth_*.tiff"))
    if len(files) < 2:
        raise SystemExit(f"{folder.as_posix()}에 depth_*.tiff가 {len(files)}장 있습니다. 2장 이상 있어야 합니다. "
                         "실습 5에서 5_capture_series.py로 찍었는지(카메라 없이 연습하려면 python 0_make_sample.py 다음 python 7_spatial_filter.py sample), 터미널이 code/D1 폴더인지 확인하세요.")
    stack = np.stack([cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in files])
    stack[stack <= 0] = np.nan
    return stack


def smoothing_of(folder):
    """5_capture_series.py가 series.json에 적어 둔, 그 폴더를 찍을 때의 표면 평활화 값. 없으면 None."""
    f = folder / "series.json"
    return json.loads(f.read_text(encoding="utf-8")).get("surface_smoothing") if f.is_file() else None


def median_filter(depth):
    """depth 한 장에 중앙값 필터를 건다. 빈 픽셀은 그대로 빈 픽셀이다."""
    valid = np.isfinite(depth) & (depth > 0)
    filled = np.where(valid, depth, 0).astype(np.float32)
    # TODO(빈칸 1): filled에 KSIZE 크기 중앙값 필터를 건다 (t21).
    blurred = cv2.medianBlur(filled, KSIZE)
    blurred[~valid] = np.nan
    blurred[blurred <= 0] = np.nan
    return blurred


def noise(stack):
    """픽셀마다 장 사이 표준편차(mm)."""
    # TODO(빈칸 2): 장 방향(axis=0)으로 NaN을 빼고 표준편차를 구한다 (t17).
    return np.nanstd(stack, axis=0)


def report(label, jitter, mask):
    j = jitter[mask]
    median, p95 = float(np.median(j)), float(np.percentile(j, 95))
    print(f"{label}: 노이즈 중앙값 {median:.3f} mm, 95백분위 {p95:.3f} mm")
    return {"median_mm": round(median, 3), "p95_mm": round(p95, 3)}


def edge_row(mean_depth):
    """물체 가장자리(8~150 mm 단차)가 가장 많이 걸친 행 번호 v와 그 행에서 단차가 가장 큰 열 번호 u."""
    step = np.nan_to_num(np.abs(np.diff(mean_depth, axis=1)), nan=0.0)
    step = np.where((step >= 8) & (step <= 150), step, 0)
    if step.max() == 0:
        print("물체 가장자리를 찾지 못해 가운데 행을 씁니다.")
        return mean_depth.shape[0] // 2, mean_depth.shape[1] // 2
    v = int(np.argmax((step > 0).sum(axis=1)))
    return v, int(np.argmax(step[v]))


def draw_profiles(curves, u0, v, path):
    """단면 그림. curves = [(이름, 값 배열, BGR)]. 글자는 OpenCV 글꼴 때문에 영어로 쓴다."""
    w, h, left, bottom = 900, 520, 80, 60
    canvas = np.full((h, w, 3), 255, np.uint8)
    values = np.concatenate([c[1][np.isfinite(c[1])] for c in curves])
    lo, hi = float(values.min()) - 2, float(values.max()) + 2

    def x_of(i):
        return int(left + i * (w - left - 20) / (2 * HALF))

    def y_of(z):
        return int(h - bottom - (z - lo) * (h - bottom - 30) / (hi - lo))

    for z in np.linspace(lo, hi, 6):
        cv2.line(canvas, (left, y_of(z)), (w - 20, y_of(z)), (230, 230, 230), 1)
        cv2.putText(canvas, f"{z:.0f}", (10, y_of(z) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    for i in range(0, 2 * HALF + 1, 20):
        cv2.putText(canvas, str(u0 - HALF + i), (x_of(i) - 15, h - bottom + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    cv2.putText(canvas, f"depth (mm) along row v={v}, x = u (px)", (left, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    for k, (name, y, color) in enumerate(curves):
        pts = [(x_of(i), y_of(z)) for i, z in enumerate(y) if np.isfinite(z)]
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, color, 2)
        cv2.putText(canvas, name, (left + 10 + k * 260, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.imwrite(str(path), canvas)
    return canvas


def main() -> None:
    raw = load(RAW_DIR)
    filtered = np.stack([median_filter(f) for f in raw])
    both = np.isfinite(raw).all(axis=0) & np.isfinite(filtered).all(axis=0)  # 전후 같은 픽셀로 비교한다
    strong = load(STRONG_DIR) if STRONG_DIR is not None and STRONG_DIR.is_dir() else None
    if strong is not None:
        both &= np.isfinite(strong).all(axis=0)
    print(f"{RAW_DIR.as_posix()}: {len(raw)}장, 표면 평활화 {smoothing_of(RAW_DIR) or '기록 없음'}, 비교에 쓴 픽셀 {both.mean():.1%}")

    summary = {"ksize": KSIZE, "pixels_pct": round(float(both.mean()) * 100, 2)}
    summary["before"] = report("필터 전", noise(raw), both)
    summary["after"] = report(f"필터 후 (medianBlur {KSIZE}×{KSIZE})", noise(filtered), both)
    if strong is not None:
        summary["strong"] = report(f"카메라 Strong ({STRONG_DIR.name}, 표면 평활화 {smoothing_of(STRONG_DIR) or '기록 없음'})", noise(strong), both)

    v, u = edge_row(np.nanmean(raw, axis=0))
    u0 = min(max(u, HALF), raw.shape[2] - HALF - 1)
    cols = slice(u0 - HALF, u0 + HALF + 1)
    curves = [("before", raw[0, v, cols], (150, 150, 150)), (f"median {KSIZE}x{KSIZE}", filtered[0, v, cols], (200, 90, 0))]
    if strong is not None:
        curves.append(("카메라 Strong", strong[0, v, cols], (0, 80, 220)))
    print(f"가장자리 단면: 행 v={v}, 열 u={u0 - HALF}~{u0 + HALF} (첫 장). 그림에서 가장자리 모양과 얇은 부분을 비교한다")
    summary["edge_row_v"] = v

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "spatial_filter.json").write_text(json.dumps(summary), encoding="utf-8")
    canvas = draw_profiles(curves, u0, v, OUT_DIR / "spatial_filter.png")
    print("저장:", (OUT_DIR / "spatial_filter.png").resolve())
    cv2.imshow("edge profile", canvas)
    print("창이 뜨면 아무 키나 누르면 끝납니다. 창이 뜨지 않는 환경이면 Ctrl+C로 끝내세요.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
