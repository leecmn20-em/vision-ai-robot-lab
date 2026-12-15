"""D2 9_robot_updown — 찍어 둔 사진에서 물체 수 n을 세고, 로봇 끝단을 지금 자리에서 아래로 내렸다가 제자리로 올리기를 n번 한다.

연습: python 9_robot_updown.py sample   연습 영상(captures/sample)과 연습 로봇. 이동 명령을 화면에 출력만 한다
      python 9_robot_updown.py          우리 조 사진(captures)과 연습 로봇
확인: python 9_robot_updown.py check    실습실 로봇의 상태만 읽는다. 로봇은 움직이지 않는다. 상태 포트가 닫힌 로봇은 펜던트에서 브리지 스크립트를 실행해야 읽는다
실행: python 9_robot_updown.py real     우리 조 사진과 실습실 로봇. 펜던트에서 브리지 스크립트를 실행해야 하고, Enter를 눌러야 움직인다
- 물체 수는 3_find_objects.py와 같은 계산으로 센다. 사진은 1_capture_pair.py로 찍은 captures의 사진이다. 카메라는 쓰지 않는다.
- 로봇은 X, Y와 자세를 그대로 두고 Z만 DOWN_MM만큼 내렸다가 처음 Z로 올린다. 처음 Z보다 위로, 처음 Z − DOWN_MM보다 아래로는 가지 않는다.
- 이동은 ../D6/robot_io.py의 move_to()를 거친다. 비상정지, 최저 높이, 범위, 속도, 제한 시간 검사에 걸리면 움직이지 않고 멈춘다.
- 이동 중에 세우려면 펜던트의 비상정지를 누른다. 키보드로는 세울 수 없다.
"""

import importlib
import importlib.util
import math
import sys
from pathlib import Path

import cv2
import numpy as np

fo = importlib.import_module("3_find_objects")  # 파일 이름이 숫자로 시작해 import 문으로는 읽지 못한다

# 칠판의 우리 조 로봇 IP. 예: "192.168.3.10"
ROBOT_IP = None

DOWN_MM = 50.0  # 한 번에 내려가는 거리 (mm)
SPEED_MM_S = 20.0  # 이동 속도 (mm/s)
SPEED_MAX_MM_S = 20.0  # 속도 상한. SPEED_MM_S가 이보다 크면 움직이지 않는다
TIMEOUT_S = 15.0  # 한 번 이동이 이 시간 안에 끝나지 않으면 멈춘다
MAX_COUNT = 10  # 물체가 이보다 많이 잡히면 잘못 찾은 것으로 보고 움직이지 않는다
CLEAR_MM = 200.0  # 가장 낮게 내려갔을 때 카메라와 가장 높은 물체 사이에 남아야 하는 거리 (mm)
XY_TOL_MM = 1.0  # X, Y는 처음 자리에서 이 안에만 둔다
DOWN_MAX_MM = 50.0  # DOWN_MM 상한. 사진이 옛것이어도 이보다 더 내려가지 않는다

ARGS = sys.argv[1:]
PRACTICE = "sample" in ARGS  # 연습 영상
REAL = "real" in ARGS  # 실습실 로봇을 움직인다
CHECK = "check" in ARGS  # 실습실 로봇의 상태만 읽는다
CAP = Path("captures/sample") if PRACTICE else Path("captures")


def load_robot_io():
    """../D6/robot_io.py를 파일 경로로 읽는다. 이 파일이 code/D2에 있든 code/D2/정답에 있든 code/D6를 찾는다."""
    here = Path(__file__).resolve().parent
    for root in (here.parent, here.parent.parent):
        path = root / "D6" / "robot_io.py"
        if path.exists():
            spec = importlib.util.spec_from_file_location("robot_io", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["robot_io"] = module
            spec.loader.exec_module(module)
            return module
    raise SystemExit("code/D6/robot_io.py가 없습니다. git pull로 code 폴더를 다시 받으세요.")


rio = load_robot_io()


def count_objects() -> tuple[int, float]:
    """찍어 둔 사진에서 물체 수와, 가장 낮게 내려갔을 때 카메라와 가장 높은 물체 사이에 남는 거리(mm)를 구한다."""
    floor = cv2.imread(str(CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(CAP / "scene_depth.tiff"), cv2.IMREAD_UNCHANGED)
    if floor is None or depth is None:
        how = "python 0_make_sample.py" if PRACTICE else "1_capture_pair.py"
        raise SystemExit(f"{CAP.as_posix()}에 floor_depth.tiff, scene_depth.tiff가 없습니다. code/D2 폴더에서 실행했는지 보고, {how}를 먼저 실행하세요.")
    objects, _ = fo.find_objects(floor, depth)
    floor_mm = float(np.median(floor[floor > 0]))  # 카메라에서 바닥까지 거리
    tallest = max((o["height"] for o in objects), default=0.0)
    print(f"찾은 물체 {len(objects)}개 (H_MIN {fo.H_MIN:g} mm, MIN_AREA {fo.MIN_AREA:g} px), 가장 높은 물체 {tallest:.1f} mm, 카메라에서 바닥까지 {floor_mm:.0f} mm")
    return len(objects), floor_mm - tallest - DOWN_MM


def check_count(n: int, clear_mm: float) -> None:
    """움직이기 전에 물체 수와 남는 거리를 본다. 걸리면 움직이지 않는다."""
    if not 0 < DOWN_MM <= DOWN_MAX_MM:
        raise SystemExit(f"DOWN_MM은 0보다 크고 {DOWN_MAX_MM:g} mm 이하로 씁니다.")
    if n == 0:
        raise SystemExit("찾은 물체가 없어 움직이지 않습니다. 물체를 놓고 1_capture_pair.py로 다시 찍으세요.")
    if n > MAX_COUNT:
        raise SystemExit(f"물체가 {n}개로 {MAX_COUNT}개보다 많아 움직이지 않습니다. 3_find_objects.py의 H_MIN, MIN_AREA를 확인하세요.")
    if clear_mm < CLEAR_MM:
        raise SystemExit(f"{DOWN_MM:g} mm 내려가면 카메라와 가장 높은 물체 사이가 {clear_mm:.0f} mm로 {CLEAR_MM:g} mm보다 가까워 움직이지 않습니다.")
    print(f"{DOWN_MM:g} mm 내려가도 카메라와 가장 높은 물체 사이에 {clear_mm:.0f} mm가 남습니다.")


def open_real(bridge: bool):
    """실습실 로봇에 연결한다. bridge가 False면 상태만 읽는다."""
    if not ROBOT_IP:
        raise SystemExit("맨 위 ROBOT_IP에 칠판의 우리 조 로봇 IP를 넣으세요.")
    try:
        robot = rio.RealRobot(ROBOT_IP, bridge)
        try:
            robot.wait_ready()
        except BaseException:
            robot.close()
            raise
    except rio.SafetyError as e:
        raise SystemExit(f"로봇 연결 실패: {e}") from None
    return robot


def show_state() -> None:
    """실습실 로봇의 상태를 읽어 보여 준다. 로봇은 움직이지 않는다."""
    robot = open_real(False)
    try:
        pose = robot.tool_pose()
        print(f"끝단: X {pose.x_mm:.1f}  Y {pose.y_mm:.1f}  Z {pose.z_mm:.1f} mm  자세 {tuple(round(a, 1) for a in pose.rotation_deg)}°")
        if robot.sees_safety():
            print("움직여도 되는 상태:", "예" if robot.estop_released() else "아니오 (비상정지, 충돌, 안전 정지 가운데 하나가 걸려 있다)")
        else:
            print("움직여도 되는 상태: 이 PC에서 알 수 없습니다. 펜던트 화면으로 확인하세요.")
    finally:
        robot.close()


def limits_around(start):
    """처음 자리에서 Z만 DOWN_MM 아래까지 허용하는 범위. 그 밖의 목표는 move_to()가 거부한다."""
    low = start.z_mm - DOWN_MM
    return rio.Limits(
        practice=not REAL,
        ip=ROBOT_IP,
        z_min_mm=low,
        workspace_mm=(
            (start.x_mm - XY_TOL_MM, start.x_mm + XY_TOL_MM),
            (start.y_mm - XY_TOL_MM, start.y_mm + XY_TOL_MM),
            (low, start.z_mm + XY_TOL_MM),
        ),
        speed_max_mm_s=SPEED_MAX_MM_S,
        timeout_s=TIMEOUT_S,
        tool_rotation_deg=start.rotation_deg,
    )


def updown(robot, n: int) -> None:
    """지금 자리에서 Z만 내렸다가 올리기를 n번 한다."""
    start = robot.tool_pose()
    limits = limits_around(start)
    # TODO(빈칸): 내려갈 자리의 Z. 처음 Z에서 DOWN_MM만큼 아래다.
    down_z = ____
    down = rio.Pose(start.x_mm, start.y_mm, down_z, start.rotation_deg)
    print(f"처음 Z {start.z_mm:.1f} mm, 내려갈 Z {down_z:.1f} mm, 속도 {SPEED_MM_S:g} mm/s, {n}번")
    if REAL:
        input("로봇 둘레에 손과 물건이 없는지 보고, 한 명이 펜던트 비상정지에 손을 올린 뒤 Enter를 누르세요. 그만두려면 Ctrl+C.")
    for i in range(1, n + 1):
        rio.move_to(robot, limits, down, SPEED_MM_S)
        low = robot.tool_pose().z_mm
        rio.move_to(robot, limits, start, SPEED_MM_S)
        print(f"{i}번째: 내려간 Z {low:.1f} mm, 돌아온 Z {robot.tool_pose().z_mm:.1f} mm")
    end = robot.tool_pose()
    moved = math.dist((start.x_mm, start.y_mm, start.z_mm), (end.x_mm, end.y_mm, end.z_mm))
    print(f"끝. 처음 자리와 지금 자리의 차이 {moved:.2f} mm")


def main() -> None:
    for name in ("3_find_objects.py", "9_robot_updown.py"):
        if "_" * 4 in (Path(__file__).parent / name).read_text(encoding="utf-8"):
            raise SystemExit(f"{name}에 빈칸이 남았습니다. 빈칸을 모두 채운 뒤 다시 실행하세요.")
    if CHECK:
        show_state()
        return
    if REAL and PRACTICE:
        raise SystemExit("real은 우리 조 사진으로만 실행합니다. sample을 빼고 python 9_robot_updown.py real로 실행하세요.")
    n, clear_mm = count_objects()
    check_count(n, clear_mm)
    if REAL:
        robot = open_real(True)
    else:
        print("연습 로봇으로 실행합니다. 실습실 로봇은 움직이지 않습니다.")
        robot = rio.FakeRobot()
    try:
        updown(robot, n)
    except rio.SafetyError as e:
        raise SystemExit(f"멈춤: {e}") from None
    finally:
        robot.close()


if __name__ == "__main__":
    main()
