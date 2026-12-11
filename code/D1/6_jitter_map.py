"""D1 6_jitter_map — 5_capture_series.py로 찍은 depth 여러 장에서, 픽셀마다 노이즈와 빈 픽셀을 그림으로 보여 준다.

실행: python 6_jitter_map.py exp_a
결과: 창 하나에 왼쪽 노이즈 사진, 오른쪽 빈 픽셀 사진. 같은 그림을 captures/exp_a/jitter_map.png로, 출력한 수치를 captures/exp_a/jitter.json으로 저장
- 노이즈 사진: 픽셀마다 장 사이 표준편차. 파랑 0 mm ~ 빨강 JITTER_MAX 이상. 한 번이라도 빈 픽셀이었던 픽셀은 검정
- 빈 픽셀 사진: 픽셀마다 빈 픽셀이었던 장의 비율. 검정 0% ~ 흰색 100%
- 빈칸 1은 t16_stack.py, 빈칸 2는 t17_nanstd.py와 같은 내용이다.
"""

import json
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 어느 t파일과 같은 줄인지는 이 파일 맨 위 설명에 있습니다.")

JITTER_MAX = 2.0  # 노이즈 사진 색 범위 (mm)
warnings.simplefilter("ignore", RuntimeWarning)  # 모든 장이 빈 픽셀인 자리는 nanstd가 경고를 낸다

if len(sys.argv) < 2:
    raise SystemExit("폴더 이름을 적어 주세요. 예: python 6_jitter_map.py exp_a (카메라 없이 연습할 때: python 6_jitter_map.py sample)")
folder = Path("captures") / sys.argv[1]
if not folder.is_dir():
    raise SystemExit(f"{folder} 폴더가 없습니다. 5_capture_series.py에 준 폴더 이름과 같은지, 터미널이 code/D1 폴더인지 확인하세요. "
                     "카메라 없이 연습하려면 python 0_make_sample.py를 먼저 실행합니다.")
files = sorted(folder.glob("depth_*.tiff"))
if len(files) < 2:
    raise SystemExit(f"{folder}에 depth_*.tiff가 {len(files)}장 있습니다. 2장 이상 있어야 합니다. 5_capture_series.py 촬영이 끝났는지 확인하세요.")
frames = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for f in files]

# TODO(빈칸 1): 여러 장을 한 배열로 쌓는다.
stack = np.stack(frames)
stack[stack <= 0] = np.nan  # 0 이하도 빈 픽셀로 본다
# TODO(빈칸 2): 픽셀마다 장 방향으로 NaN을 빼고 표준편차를 구한다.
jitter = np.nanstd(stack, axis=0)
missing = np.isnan(stack).mean(axis=0)  # 픽셀마다 빈 픽셀이었던 장의 비율
always = missing == 0  # 모든 장에서 잰 픽셀

print(f"{len(files)}장, 모든 장에서 잰 픽셀 {always.mean():.1%}")
summary = {"frames": len(files), "valid_all_pct": round(float(always.mean()) * 100, 2)}
if always.any():
    j = jitter[always]
    print(f"노이즈 중앙값 {np.median(j):.2f} mm, 95백분위 {np.percentile(j, 95):.2f} mm, 최댓값 {j.max():.2f} mm")
    summary["median_mm"] = round(float(np.median(j)), 3)
    summary["p95_mm"] = round(float(np.percentile(j, 95)), 3)
    summary["max_mm"] = round(float(j.max()), 3)
series_file = folder / "series.json"  # 예전에 찍은 폴더에는 표면 평활화 값이 없을 수 있다
if series_file.is_file():
    smoothing = json.loads(series_file.read_text(encoding="utf-8")).get("surface_smoothing")
    if smoothing is not None:
        print(f"표면 평활화 (찍을 때 값): {smoothing}")
(folder / "jitter.json").write_text(json.dumps(summary), encoding="utf-8")

left = cv2.applyColorMap((np.clip(np.nan_to_num(jitter) / JITTER_MAX, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
left[~always] = 0
right = cv2.cvtColor((missing * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
both = cv2.hconcat([left, right])
cv2.imwrite(str(folder / "jitter_map.png"), both)
cv2.namedWindow("jitter | missing", cv2.WINDOW_NORMAL)
s = min(1000 / both.shape[1], 640 / both.shape[0])  # 창이 작게 뜨지 않게 화면에 맞춰 키운다
cv2.resizeWindow("jitter | missing", int(both.shape[1] * s), int(both.shape[0] * s))
cv2.imshow("jitter | missing", both)
print("창이 뜨면 아무 키나 누르면 끝납니다. 창이 뜨지 않는 환경이면 Ctrl+C로 끝내세요.")
cv2.waitKey(0)
cv2.destroyAllWindows()
