"""D1 1_live_view — 컬러와 depth를 계속 찍어 두 창에 보여 주고, 숫자 키를 누르면 그 순간을 저장한다.

실행: python 1_live_view.py
조작: 숫자 키 = 지금 화면 저장 (아래 SAVE_KEYS), q 또는 Esc = 종료
결과: captures/live_<이름>.png (왼쪽 컬러, 오른쪽 depth 창). 같은 키를 다시 누르면 덮어쓴다.
- 빈칸 두 줄은 t04_normalize.py, t06_colormap.py에서 채운 줄과 같다.
"""

from pathlib import Path

import cv2
import numpy as np
from mecheye.area_scan_3d_camera import Camera, Frame2DAnd3D
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 어느 t파일과 같은 줄인지는 이 파일 맨 위 설명에 있습니다.")

NEAR, FAR = 300.0, 600.0  # 표시 범위 (mm). NANO-GL 측정 거리
SAVE_DIR = Path("captures")
SAVE_KEYS = {  # 키: 저장 이름
    "0": "floor",  # 빈 작업대 바닥
    "1": "box",  # 무광 종이 상자
    "2": "metal",  # 반짝이는 금속 물체
    "3": "black",  # 검은 물체
    "4": "clear",  # 투명한 물체
    "5": "near",  # 손이 검게 바뀐 순간
}


def depth_to_view(depth: np.ndarray) -> np.ndarray:
    """depth(mm)를 컬러맵 영상으로 바꾼다. 빈 픽셀은 검정."""
    valid = np.isfinite(depth) & (depth > 0)
    # TODO(빈칸 1): NEAR는 0, FAR는 255가 되게 바꾼다. t04와 같다.
    scaled = np.clip((depth-NEAR)*255/(FAR-NEAR), 0, 255)
    view = cv2.applyColorMap(np.nan_to_num(scaled).astype(np.uint8), cv2.COLORMAP_JET)
    # TODO(빈칸 2): 빈 픽셀을 검정으로 칠한다. t06과 같다.
    view[~valid] = 0
    return view


def save_view(name: str, color: np.ndarray, view: np.ndarray) -> None:
    """컬러와 depth 창을 옆으로 붙여 captures/live_<name>.png로 저장한다."""
    if color.ndim == 2:
        color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
    view = cv2.resize(view, (color.shape[1], color.shape[0]), interpolation=cv2.INTER_NEAREST)
    SAVE_DIR.mkdir(exist_ok=True)
    path = SAVE_DIR / f"live_{name}.png"
    cv2.imwrite(str(path), cv2.hconcat([color, view]))
    print("저장:", path)


def main() -> None:
    camera = Camera()
    if not find_and_connect(camera):  # 찾은 카메라 목록을 보여 주고 번호를 입력받는다
        return
    print("저장 키:", ", ".join(f"{k}={v}" for k, v in SAVE_KEYS.items()), "/ 종료: q 또는 Esc")
    cv2.namedWindow("color", cv2.WINDOW_NORMAL)
    cv2.namedWindow("depth", cv2.WINDOW_NORMAL)
    count = 0
    try:
        while True:
            frame = Frame2DAnd3D()
            status = camera.capture_2d_and_3d(frame)
            if not status.is_ok():
                show_error(status)
                break
            color = frame.frame_2d().get_color_image().data()
            depth = frame.frame_3d().get_depth_map().data()
            count += 1
            if count == 1:  # 첫 장 크기로 두 창을 화면에 맞게 키워 나란히 놓는다
                h, w = depth.shape
                s = min(640 / w, 512 / h)
                for i, name in enumerate(("color", "depth")):
                    cv2.resizeWindow(name, int(w * s), int(h * s))
                    cv2.moveWindow(name, i * (int(w * s) + 10), 0)
            view = depth_to_view(depth)
            cv2.imshow("color", color)
            cv2.imshow("depth", view)
            key = cv2.waitKey(1)
            if key in (ord("q"), 27):
                break
            if key != -1 and chr(key & 0xFF) in SAVE_KEYS:
                save_view(SAVE_KEYS[chr(key & 0xFF)], color, view)
    finally:
        camera.disconnect()
        cv2.destroyAllWindows()
    print("찍은 장 수:", count)


if __name__ == "__main__":
    main()
