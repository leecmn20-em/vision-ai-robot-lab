"""D1 2_capture — 컬러 영상과 depth map을 한 번 찍어 저장하고, 저장한 값이 그대로인지 확인한다.

실행: python 2_capture.py box   (box는 찍은 물체 이름. 영어로 짧게)
결과: captures/color.png, captures/depth.tiff, captures/depth_vis.png (실행할 때마다 덮어쓴다)
      captures/depth_vis_box.png (이름별로 남는다), captures/capture_log.csv (실행마다 한 줄씩 덧붙인다)
- 빈칸 1은 t08_save_tiff.py와 같은 내용이다. 빈칸 2는 t06_colormap.py의 ~valid를 이용해 비율을 구한다.
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from mecheye.area_scan_3d_camera import Camera, Frame2DAnd3D
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 어느 t파일과 같은 줄인지는 이 파일 맨 위 설명에 있습니다.")

SAVE_DIR = Path("captures")
LOG_FIELDS = ["name", "shot", "color_h", "color_w", "depth_h", "depth_w", "nan_ratio_pct"]


def depth_to_color(depth: np.ndarray) -> np.ndarray:
    """depth map(mm)을 눈으로 볼 수 있는 컬러 영상으로 바꾼다. 측정 못 한 픽셀은 검은색."""
    valid = np.isfinite(depth) & (depth > 0)
    scaled = np.zeros(depth.shape, np.uint8)
    if valid.any():
        near, far = depth[valid].min(), depth[valid].max()
        scaled[valid] = ((depth[valid] - near) / max(far - near, 1e-6) * 255).astype(np.uint8)
    vis = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    vis[~valid] = 0
    return vis


def save_log(name: str, color: np.ndarray, depth: np.ndarray, nan_ratio: float) -> None:
    """이번 촬영의 크기와 빈 픽셀 비율을 capture_log.csv에 한 줄 덧붙이고, 4_depth_click.py가 읽을 capture.json을 쓴다."""
    row = {
        "name": name,
        "shot": datetime.now().isoformat(timespec="seconds"),  # 촬영 시각. 4_depth_click.py가 클릭 기록에 같이 적는다
        "color_h": color.shape[0],
        "color_w": color.shape[1],
        "depth_h": depth.shape[0],
        "depth_w": depth.shape[1],
        "nan_ratio_pct": round(float(nan_ratio) * 100, 2),
    }
    log = SAVE_DIR / "capture_log.csv"
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    (SAVE_DIR / "capture.json").write_text(json.dumps(row), encoding="utf-8")
    print("기록:", log)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("찍은 물체 이름을 영어로 적어 주세요. 예: python 2_capture.py box")
    name = sys.argv[1]
    camera = Camera()
    if not find_and_connect(camera):  # 찾은 카메라 목록을 보여 주고 번호를 입력받는다
        return
    try:
        frame = Frame2DAnd3D()
        status = camera.capture_2d_and_3d(frame)  # 컬러와 depth를 한 번에 찍는다
        if not status.is_ok():
            show_error(status)
            return
        color = frame.frame_2d().get_color_image().data()  # H x W x 3, uint8 (BGR)
        depth = frame.frame_3d().get_depth_map().data()  # H x W, float32, 단위 mm
    finally:
        camera.disconnect()

    print("컬러 영상 크기:", color.shape, color.dtype)
    print("depth map 크기:", depth.shape, depth.dtype)

    SAVE_DIR.mkdir(exist_ok=True)
    cv2.imwrite(str(SAVE_DIR / "color.png"), color)
    cv2.imwrite(str(SAVE_DIR / "depth.tiff"), depth)  # float32 그대로 저장 (mm 값 보존)
    vis = depth_to_color(depth)
    cv2.imwrite(str(SAVE_DIR / "depth_vis.png"), vis)
    cv2.imwrite(str(SAVE_DIR / f"depth_vis_{name}.png"), vis)
    print("저장:", SAVE_DIR.resolve())

    # TODO(빈칸 1): 저장한 depth를 값 그대로 다시 읽는 옵션을 넣는다.
    back = cv2.imread(str(SAVE_DIR / "depth.tiff"), cv2.IMREAD_UNCHANGED)
    print("다시 읽은 값이 같은가:", np.array_equal(depth, back, equal_nan=True))
    # TODO(빈칸 2): 빈 픽셀의 비율을 구한다. 빈 픽셀은 잰 픽셀(valid)이 아닌 픽셀이다(t06의 ~valid).
    valid = np.isfinite(depth) & (depth > 0)  # 잰 픽셀. NaN과 0 이하는 빈 픽셀로 본다
    nan_ratio = np.mean(~valid)
    print(f"빈 픽셀: {nan_ratio:.1%}")
    save_log(name, color, depth, nan_ratio)


if __name__ == "__main__":
    main()
