"""D5 실습 1 더 해 보기 — 같은 장면을 5번 찍어 픽셀마다 중앙값으로 합치면 depth 잡음과 빈 픽셀이 얼마나 줄어드는지 본다.

한 장은 잡음이 있고, 어느 장에서는 비었던 픽셀이 다른 장에서는 값이 있을 수 있다. 중앙값으로 합치면 잡음이 줄고 빈 픽셀이 채워진다. 대신 찍는 시간이 5배다.
실행: python 1c_multi_frame.py         (물체를 놓은 그대로 두고. 카메라로 5번 찍는다)
연습: python 1c_multi_frame.py sample  (카메라 없이. captures/sample의 장면 depth 한 장에 잡음과 빈 픽셀을 일부러 더해 5장을 만든다. 더하는 값은 가정이지 실측이 아니다)
결과: 화면에 물체마다 한 장과 합친 값 비교 표, multi_frame.csv, captures/scene_depth_median.tiff (연습이면 captures/sample). 2_pick_target.py가 읽는 scene_depth.tiff는 바꾸지 않는다
- 평면 잔차(mm): 물체 마스크 안 depth에 평면을 맞추고 남는 차이의 표준편차 꼴 값(MAD×1.4826). 윗면이 평평한 물체에서 잡음 크기를 본다. 옆면이 마스크에 섞이면 커진다
- 한 장 값은 5장 각각을 잰 평균이다. 합친 값은 중앙값 장면 한 장에서 잰 값이다
"""

import csv
import importlib
import time
import warnings

import cv2
import numpy as np

from detector import detect, device, load_model

pick = importlib.import_module("2_pick_target")  # python 1c_multi_frame.py sample이면 captures/sample
N_FRAMES = 5
SIGMA_SYN, DROP_SYN = 0.3, 0.02  # 연습에서만: 장마다 더하는 depth 잡음 σ(mm)와 빈 픽셀로 만드는 비율. 실습실 카메라 값이 아니라 가정이다 [확인 필요]
OUT_PATH = pick.OUT_DIR / "multi_frame.csv"
STACK_PATH = pick.CAP / "scene_depth_median.tiff"
warnings.filterwarnings("ignore", message="All-NaN slice")  # 5장 모두 빈 픽셀이면 nan이 나오는 것은 정상이다


def empty(depth: np.ndarray) -> np.ndarray:
    return ~(np.isfinite(depth) & (depth > 0))


def synthetic_frames(base: np.ndarray) -> list[np.ndarray]:
    """연습: depth 한 장에 장마다 다른 잡음과 빈 픽셀을 더해 N_FRAMES장을 만든다."""
    rng = np.random.default_rng(13)
    frames = []
    for _ in range(N_FRAMES):
        f = base + rng.normal(0, SIGMA_SYN, base.shape).astype(np.float32)
        f[rng.random(base.shape) < DROP_SYN] = np.nan
        frames.append(f)
    return frames


def capture_frames() -> tuple[np.ndarray, list[np.ndarray]]:
    """실제: 카메라로 N_FRAMES번 찍는다. (첫 장의 컬러, depth 장들)."""
    cap = importlib.import_module("1_capture_scene")  # mecheye는 카메라로 찍을 때만 필요하다
    camera = cap.Camera()
    if not cap.find_and_connect(camera):
        raise SystemExit("카메라에 연결하지 못했습니다.")
    frames, color = [], None
    try:
        for i in range(N_FRAMES):
            t0 = time.perf_counter()
            shot = cap.capture(camera)
            if shot is None:
                raise SystemExit("촬영에 실패했습니다.")
            color = shot[0] if color is None else color
            frames.append(shot[1].astype(np.float32))
            print(f"촬영 {i + 1}/{N_FRAMES}: {time.perf_counter() - t0:.1f}초")
    finally:
        camera.disconnect()
    return color, frames


def plane_noise(depth: np.ndarray, region: np.ndarray) -> float:
    """마스크 안 depth에 평면을 맞추고 남는 차이의 MAD×1.4826 (mm). 물체 윗면은 평평하므로 남는 것이 잡음이다."""
    ys, xs = np.nonzero(region & ~empty(depth))
    if ys.size < 10:
        return float("nan")
    a = np.column_stack([np.ones(ys.size), xs, ys])
    z = depth[ys, xs].astype(np.float64)
    r = z - a @ np.linalg.lstsq(a, z, rcond=None)[0]
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def measure_all(mask: np.ndarray, frames: list[np.ndarray], stack: np.ndarray) -> dict | None:
    """물체 하나를 장마다 잰 값과 합친 값. 마스크 안이 합친 depth에서도 모두 비면 None."""
    merged = pick.measure(mask, stack)
    if merged is None:
        return None
    region = np.zeros(stack.shape, np.uint8)
    cv2.drawContours(region, [merged["contour"]], -1, 1, cv2.FILLED)
    zone = region > 0
    singles = [pick.measure(mask, f) for f in frames]
    zs = [s["z"] for s in singles if s is not None]
    return {
        "z_min": min(zs),
        "z_max": max(zs),
        "z_stack": merged["z"],
        "noise_one": float(np.nanmean([plane_noise(f, zone) for f in frames])),
        "noise_stack": plane_noise(stack, zone),
        "empty_one": float(np.mean([100 * empty(f)[zone].mean() for f in frames])),
        "empty_stack": 100 * float(empty(stack)[zone].mean()),
    }


def main() -> None:
    dev = device()
    model, _ = load_model(dev)
    if pick.PRACTICE:
        color = cv2.imread(str(pick.COLOR_PATH))
        base = cv2.imread(str(pick.DEPTH_PATH), cv2.IMREAD_UNCHANGED)
        if color is None or base is None:
            raise SystemExit(f"{pick.CAP.as_posix()}에 장면이 없습니다. python 0_make_sample.py를 먼저 실행하세요.")
        frames = synthetic_frames(base)
        print(f"연습: 장면 depth 한 장에 장마다 잡음 σ {SIGMA_SYN} mm와 빈 픽셀 {100 * DROP_SYN:.0f}%를 일부러 더해 {N_FRAMES}장을 만들었다 (가정값, 실측 아님)")
    else:
        color, frames = capture_frames()
    stack = np.nanmedian(np.stack([np.where(empty(f), np.nan, f) for f in frames]), axis=0).astype(np.float32)
    cv2.imwrite(str(STACK_PATH), stack)
    masks, labels, _ = detect(model, color, dev)  # 컬러 한 장으로 찾은 마스크를 5장과 합친 depth에 같이 쓴다
    print(f"{N_FRAMES}장 한 장 평균 → 합친 값 (평면 잔차 mm, 마스크 안 빈 픽셀 %)")
    print(" #  클래스  Z 한 장 범위(mm)    Z 합침   잔차 한 장→합침   빈 픽셀(%) 한 장→합침")
    rows = []
    for mask, label in zip(masks, labels):
        m = measure_all(mask, frames, stack)
        if m is None:
            continue
        i = len(rows)
        rows.append([i, int(label)] + [round(m[k], 3) for k in ("z_min", "z_max", "z_stack", "noise_one", "noise_stack", "empty_one", "empty_stack")])
        print(f"{i:2d} {int(label):6d}  {m['z_min']:7.2f}~{m['z_max']:7.2f}  {m['z_stack']:7.2f}   {m['noise_one']:6.3f} → {m['noise_stack']:6.3f}   {m['empty_one']:7.1f} → {m['empty_stack']:5.1f}")
    one, merged = np.mean([100 * empty(f).mean() for f in frames]), 100 * empty(stack).mean()
    filled = int((empty(frames[0]) & ~empty(stack)).sum())
    print(f"장면 전체 빈 픽셀: 한 장 평균 {one:.2f}% → 합친 뒤 {merged:.2f}%  (첫 장에서 비었다가 합친 뒤 채워진 픽셀 {filled}개)")
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "class", "z_min_one", "z_max_one", "z_stack", "noise_one", "noise_stack", "empty_pct_one", "empty_pct_stack"])
        w.writerows(rows)
    print("저장:", OUT_PATH.as_posix(), STACK_PATH.as_posix())


if __name__ == "__main__":
    main()
