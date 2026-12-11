"""D1 t20 — 카메라에 설정된 표면 평활화(Surface Smoothing)와 가장자리 보존 값을 읽기만 한다. 값은 바꾸지 않는다.

실행: python t20_smoothing_read.py
- 표면 평활화는 점군(depth)에서 이웃 픽셀을 이용해 표면의 울퉁불퉁한 노이즈를 줄이는 후처리다. 값은 Off, Weak, Normal, Strong 중 하나다.
- 이 파일은 값을 읽기만 한다. 바꿔 찍을 때는 5_capture_series.py나 3_depth_to_ply.py의 smoothing=<값> 인자를 쓴다(실습 5). 그 파일은 촬영이 끝나면 원래 값으로 되돌리지만, 강제로 끄면 안 돌아갈 수 있어서 이 파일로 값을 다시 확인한다.
"""

from pathlib import Path

from mecheye.area_scan_3d_camera import (
    Camera,
    PointCloudEdgePreservation,
    PointCloudSurfaceSmoothing,
)
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):  # 카메라에 연결하기 전에 멈춘다
    raise SystemExit("빈칸을 먼저 채우세요. 카메라에 연결하기 전에 확인합니다.")

WORDS = ["Off", "Weak", "Normal", "Strong"]  # SDK 값 0~3 (Value_Off=0 ... Value_Strong=3) 순서

camera = Camera()
if not find_and_connect(camera):
    raise SystemExit("카메라에 연결하지 못했습니다.")
try:
    user_set = camera.current_user_set()  # 카메라에서 지금 쓰는 파라미터 그룹
    # TODO(빈칸): 표면 평활화의 파라미터 이름을 넣는다. 이름은 파라미터 클래스의 .name에 있다.
    error, value = user_set.get_enum_value(PointCloudSurfaceSmoothing.name)
    if not error.is_ok():
        show_error(error)
    else:
        print("표면 평활화:", WORDS[value])
    error, edge = user_set.get_enum_value(PointCloudEdgePreservation.name)
    if error.is_ok():  # 가장자리 보존 값 0~2: Sharp, Normal, Smooth 순서
        print("가장자리 보존:", ["Sharp", "Normal", "Smooth"][edge])
finally:
    camera.disconnect()
