"""D1 5_capture_series — 같은 장면을 정한 장 수만큼 이어서 찍어 폴더 하나에 저장한다.

실행: python 5_capture_series.py 5 exp_a   (5장을 captures/exp_a 폴더에 저장)
설정을 바꿔 찍기: python 5_capture_series.py 5 exp_b exposure=16   (3D 노출 시간을 16 ms로 바꿔 찍는다. 실습 4)
                  python 5_capture_series.py 5 exp_d smoothing=off   (표면 평활화를 Off로 바꿔 찍는다. 실습 5)
                  두 인자를 같이 줄 수도 있다. 설정은 찍은 뒤 원래 값으로 되돌린다.
결과: captures/exp_a/color_000.png, depth_000.tiff, ..., depth_004.tiff, series.json(장 수, 찍을 때 3D 노출 시간 목록과 표면 평활화 값)
- 찍는 동안 카메라와 물체를 건드리지 않는다.
- 같은 폴더 이름으로 다시 실행하면 그 폴더에 앞서 찍은 color_*.png, depth_*.tiff를 지우고 새로 찍는다.
- 빈칸 1은 t15_argv.py, 빈칸 2는 t19_exposure_read.py와 같은 내용이다. 표면 평활화 값은 t20_smoothing_read.py와 같은 방법으로 읽는다.
- 인자를 틀리게 쓰면 카메라에 연결하기 전에 멈춘다. 프로그램이 도중에 실패해도 설정을 원래 값으로 되돌린다. 창을 강제로 닫으면 되돌리지 못할 수 있으니 t19, t20으로 값을 확인한다.
"""

import json
import sys
from pathlib import Path

import cv2
from mecheye.area_scan_3d_camera import (
    Camera,
    Frame2DAnd3D,
    PointCloudSurfaceSmoothing,
    Scanning3DExposureSequence,
)
from mecheye.area_scan_3d_camera_utils import find_and_connect
from mecheye.shared import show_error

if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):
    raise SystemExit("빈칸을 먼저 채우세요. 어느 t파일과 같은 줄인지는 이 파일 맨 위 설명에 있습니다.")

SMOOTHING_WORDS = ["off", "weak", "normal", "strong"]  # SDK 값 0~3 순서 (Value_Off=0 ... Value_Strong=3)
USAGE = "쓸 수 있는 인자: smoothing=off|weak|normal|strong, exposure=<ms> (예: exposure=16)"


def parse_exposure(text):
    """exposure=16 또는 exposure=8,16처럼 적은 값을 ms 숫자 리스트로 바꾼다. 범위를 벗어나면 멈춘다."""
    low, high = Scanning3DExposureSequence.range().min, Scanning3DExposureSequence.range().max
    limit = Scanning3DExposureSequence.max_size()
    try:
        times = [float(t) for t in text.split(",")]
    except ValueError:
        times = []
    if not times or len(times) > limit or any(not low <= t <= high for t in times):
        raise SystemExit(f"exposure는 {low}~{high} ms 숫자 {limit}개 이하(쉼표로 구분)여야 합니다. 예: exposure=16")
    return times


def parse_options(args):
    """smoothing=strong, exposure=16 같은 key=value 인자를 딕셔너리로 읽는다. 카메라에 연결하기 전에 확인한다."""
    options = {}
    for arg in args:
        key, _, value = arg.partition("=")
        if key == "smoothing" and value.lower() in SMOOTHING_WORDS:
            options["smoothing"] = value.lower()
        elif key == "exposure":
            options["exposure"] = parse_exposure(value)
        else:
            raise SystemExit(f"알 수 없는 인자입니다: {arg}\n{USAGE}")
    return options


def read_exposure(camera):
    """지금 3D 노출 시간 목록(ms) 리스트를 읽는다. 못 읽으면 None. t19_exposure_read.py와 같은 방법이다."""
    # TODO(빈칸 2): 3D 노출 시간 목록의 파라미터 이름. t19_exposure_read.py와 같다.
    error, sequence = camera.current_user_set().get_float_array_value(Scanning3DExposureSequence.name)
    if not error.is_ok():
        show_error(error)
        return None
    return list(sequence)


def read_smoothing(camera):
    """지금 표면 평활화 값을 Off, Weak, Normal, Strong 중 글자로 읽는다. 못 읽으면 None. t20_smoothing_read.py와 같은 방법이다."""
    error, value = camera.current_user_set().get_enum_value(PointCloudSurfaceSmoothing.name)
    if not error.is_ok():
        show_error(error)
        return None
    words = {
        PointCloudSurfaceSmoothing.Value_Off: "Off",
        PointCloudSurfaceSmoothing.Value_Weak: "Weak",
        PointCloudSurfaceSmoothing.Value_Normal: "Normal",
        PointCloudSurfaceSmoothing.Value_Strong: "Strong",
    }
    return words.get(value, str(value))


def set_smoothing(camera, word, verb):
    """표면 평활화를 word(off, weak, normal, strong)로 바꾸고 다시 읽어 출력한다. 읽은 값이 word와 같으면 True."""
    value = getattr(PointCloudSurfaceSmoothing, f"Value_{word.capitalize()}")
    status = camera.current_user_set().set_enum_value(PointCloudSurfaceSmoothing.name, value)
    if not status.is_ok():
        show_error(status)
        return False
    now = read_smoothing(camera)
    print(f"표면 평활화를 {verb}:", now)
    return now is not None and now.lower() == word


def set_exposure(camera, times, verb):
    """3D 노출 시간 목록을 times(ms)로 바꾸고 다시 읽어 출력한다. 읽은 값이 times와 같으면 True."""
    status = camera.current_user_set().set_float_array_value(Scanning3DExposureSequence.name, times)
    if not status.is_ok():
        show_error(status)
        return False
    now = read_exposure(camera)
    print(f"3D 노출 시간 목록을 {verb} (ms):", now)
    return now is not None and len(now) == len(times) and all(abs(a - b) < 1e-6 for a, b in zip(now, times))


def change_settings(camera, options, originals):
    """options에 적힌 설정을 바꾼다. 바꾸기 전 값은 originals에 적어 둔다. 하나라도 못 바꾸면 False."""
    if "smoothing" in options:
        before = read_smoothing(camera)
        if before is None or before.lower() not in SMOOTHING_WORDS:
            print("지금 표면 평활화 값을 읽지 못해 바꾸지 않습니다.")
            return False
        originals["smoothing"] = before
        print("표면 평활화 원래 값:", before)
        if not set_smoothing(camera, options["smoothing"], "바꿨습니다"):
            print("표면 평활화가 바뀐 것을 확인하지 못했습니다. 촬영하지 않습니다.")
            return False
    if "exposure" in options:
        before = read_exposure(camera)
        if before is None:
            print("지금 3D 노출 시간 목록을 읽지 못해 바꾸지 않습니다.")
            return False
        originals["exposure"] = before
        print("3D 노출 시간 목록 원래 값 (ms):", before)
        if not set_exposure(camera, options["exposure"], "바꿨습니다"):
            print("3D 노출 시간이 바뀐 것을 확인하지 못했습니다. 촬영하지 않습니다.")
            return False
    return True


def restore_settings(camera, originals):
    """바꿨던 설정을 원래 값으로 되돌리고, 되돌린 값을 다시 읽어 출력한다."""
    ok = True
    if "smoothing" in originals:
        ok = set_smoothing(camera, originals["smoothing"].lower(), "되돌렸습니다") and ok
    if "exposure" in originals:
        ok = set_exposure(camera, originals["exposure"], "되돌렸습니다") and ok
    if not ok:
        print("원래 값으로 되돌렸는지 확인하지 못했습니다. t19_exposure_read.py, t20_smoothing_read.py로 값을 확인하고 강사에게 알려 주세요.")


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("장 수와 폴더 이름을 적어 주세요. 예: python 5_capture_series.py 5 exp_a")
    # TODO(빈칸 1): 첫 번째 인자(장 수)를 정수로 바꾼다.
    count = int(sys.argv[1])
    save_dir = Path("captures") / sys.argv[2]
    options = parse_options(sys.argv[3:])
    save_dir.mkdir(parents=True, exist_ok=True)

    camera = Camera()
    if not find_and_connect(camera):
        return
    originals = {}
    try:
        if not change_settings(camera, options, originals):
            return
        old = [*save_dir.glob("color_*.png"), *save_dir.glob("depth_*.tiff")]
        for f in old:  # 남겨 두면 6_jitter_map.py가 새 장과 함께 읽는다
            f.unlink()
        if old:
            print(f"앞서 찍은 파일 {len(old)}개를 지웠습니다: {save_dir}")
        for i in range(count):
            frame = Frame2DAnd3D()
            status = camera.capture_2d_and_3d(frame)
            if not status.is_ok():
                show_error(status)
                return
            cv2.imwrite(str(save_dir / f"color_{i:03d}.png"), frame.frame_2d().get_color_image().data())
            cv2.imwrite(str(save_dir / f"depth_{i:03d}.tiff"), frame.frame_3d().get_depth_map().data())
            print(f"{i + 1}/{count} 저장")
        exposure = read_exposure(camera)  # 찍을 때 실제로 읽은 값을 남긴다 (되돌리기 전)
        smoothing = read_smoothing(camera)
    finally:
        try:
            restore_settings(camera, originals)
        finally:
            camera.disconnect()
    series = {"count": count, "exposure_ms": exposure, "surface_smoothing": smoothing}
    (save_dir / "series.json").write_text(json.dumps(series), encoding="utf-8")
    print("3D 노출 시간 목록 (ms):", exposure)
    print("표면 평활화 (Surface Smoothing):", smoothing)
    print("저장:", save_dir.resolve())


if __name__ == "__main__":
    main()
