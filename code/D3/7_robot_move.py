"""D3 7_robot_move — 실행 중에 dx dy dz(mm)를 입력하면 로봇 끝단이 지금 자리에서 그만큼 가서 그 자리에 머문다.

연습: python 7_robot_move.py sample   연습 사진(captures/sample)과 연습 로봇. 이동 명령을 화면에 출력만 한다
      python 7_robot_move.py          우리 조 사진(captures)과 연습 로봇
확인: python 7_robot_move.py check    실습실 로봇의 상태만 읽는다. 로봇은 움직이지 않는다. 상태 포트가 닫힌 로봇은 펜던트에서 브리지 스크립트를 실행해야 읽는다
실행: python 7_robot_move.py real     우리 조 사진과 실습실 로봇. 펜던트에서 브리지 스크립트를 실행해야 한다
- 입력은 「0 0 -50」처럼 dx dy dz를 띄어 적고 Enter다. 좌표(X, Y, Z)는 프로그램이 로봇에서 읽고 계산해 화면에 보여 준다.
- 로봇은 간 자리에 머문다. 다음 입력은 그 자리에서 다시 잰다. home을 입력하면 처음 자리로 돌아가고, q를 입력하면 끝낸다.
- 한 번에 가는 거리는 STEP_MAX_MM(50 mm)까지, 처음 자리에서는 RANGE_MAX_MM(100 mm)까지다. 넘는 입력은 움직이지 않고 다시 묻는다.
- plan을 입력하면 경유점 여러 개를 먼저 받고, 검사와 시뮬레이션을 거친 뒤 y 한 번에 차례로 간다. sim dx dy dz는 화면 속 로봇만 보낸다. fk q1 … q6은 관절값(°)으로 끝단 자리를 계산만 한다.
- 실습실 로봇(real)은 움직이기 전에 목표 자리를 보여 주고 한 번 더 묻는다. y를 입력해야 움직인다.
- 처음 자리는 사진을 찍은 자리다. 실습실 로봇은 captures/robot_start.json에 적어 두고 다음 실행에도 쓴다. 빈 작업대를 다시 찍으면 새로 잡는다.
- 가장 최근 사진에서 가장 높은 물체를 찾아, 목표 자리에서 카메라와 물체 사이가 CLEAR_MM보다 가까우면 움직이지 않는다.
- 이동은 ../D6/robot_io.py의 move_to()를 거친다. 비상정지, 범위, 속도, 제한 시간 검사에 걸리면 움직이지 않고 멈춘다.
- 이동 중에 세우려면 펜던트의 비상정지를 누른다. 키보드로는 세울 수 없다.
- 카메라가 손목에 달려 있다. 사진을 더 찍기 전에는 home으로 처음 자리에 돌아간다. 비상정지로 세웠으면 빈 작업대부터 다시 찍는다.
"""

import dataclasses
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import find_objects as fo
import robot_view as rv

# 칠판의 우리 조 로봇 IP. 예: "192.168.3.10"
ROBOT_IP = "192.168.3.10"

STEP_MAX_MM = 50.0  # 한 번에 가는 거리 상한
RANGE_MAX_MM = 100.0  # 처음 자리에서 떨어질 수 있는 거리 상한
SPEED_MM_S = 20.0  # 이동 속도 (mm/s)
SPEED_MAX_MM_S = 20.0  # 속도 상한. SPEED_MM_S가 이보다 크면 움직이지 않는다
TIMEOUT_S = 15.0  # 한 번 이동이 이 시간 안에 끝나지 않으면 멈춘다
CLEAR_MM = 200.0  # 목표 자리에서 카메라와 가장 높은 물체 사이에 남아야 하는 거리 (mm)
TOL_MM = 1.0  # 허용 범위의 여유
TURN_STEP_MAX_DEG = 10.0  # 한 번에 돌리는 각도 상한 (rx, ry, rz 각각)
TURN_RANGE_MAX_DEG = 20.0  # 처음 자세에서 돌릴 수 있는 각도 상한
TURN_MIN_DEG = 0.5  # 지금 자세와 목표 자세가 이보다 적게 다르면 자세를 돌리는 이동으로 보지 않는다 (로봇이 알려 주는 자세의 흔들림)
KEY_STEP_MM = 5.0  # 방향키를 한 번 누를 때 가는 거리
JOINT_SPEED_DEG_S = 5.0  # 관절 이동 속도 (°/s)
JOINT_MAX_DEG = 45.0  # 관절 이동으로 한 번에 돌릴 수 있는 관절 각도 상한
JOG_STEP_MAX_DEG = 10.0  # jog로 관절 하나를 한 번에 돌리는 각도 상한
DEMO_OFFSET_MM = (-390.0, 390.0, 0.0)  # demo에서 화면 속 로봇이 가는 거리. 이 거리는 화면 속 로봇만 간다
DEMO_REAL_OFFSET_MM = (0.0, 50.0, 0.0)  # 실습실 로봇의 demo에서 처음 자리부터 가는 거리. 숫자를 입력할 때와 같은 검사를 거친다
PLAN_MAX = 8  # plan에 넣을 수 있는 경유점 수
SINGULAR_DEG = 15.0  # 관절 3이나 관절 5가 특이점 자세(0°, 180°)에서 이 각도 안에 들면 그 경로로 가지 않는다
SLIP_MM = 0.1  # 로봇이 멈춘 자리가 목표 자리와 이만큼 달라도 거리 상한에 걸리지 않게 두는 여유
JOINT_FAST_DEG_S = 20.0  # 직선 이동 중에 관절이 이보다 빨리 돌 것 같으면 이동 속도를 낮춘다. 로봇의 관절 속도 제한에 걸려 서는 것을 막는다
SLOW_MAX_S = 12.0  # 속도를 낮춰도 한 번 이동이 이 시간을 넘으면 가지 않는다 (TIMEOUT_S보다 짧게 둔다)
REAL_EXTRA = True  # 실습실 로봇에서도 자세 돌리기, 관절 이동(homej, demo), 방향키 이동을 쓴다. 직선 이동만 쓰려면 False로 바꾼다
SIM_WINDOW = True  # 시뮬레이션 창이 멈추거나 「응답 없음」이 되는 노트북은 False로 바꾼다. 창만 안 뜨고 검사와 출력은 그대로다. keys는 못 쓴다
VIEW = None  # 시뮬레이션 창(robot_view.Preview). main()에서 만든다. open3d가 없으면 None인 채로 둔다

ARGS = sys.argv[1:]
PRACTICE = "sample" in ARGS  # 연습 사진
REAL = "real" in ARGS  # 실습실 로봇을 움직인다
CHECK = "check" in ARGS  # 실습실 로봇의 상태만 읽는다
CAP = Path("captures/sample") if PRACTICE else Path("captures")
START_PATH = CAP / "robot_start.json"  # 실습실 로봇의 처음 자리


def load_robot_io():
    """../D6/robot_io.py를 파일 경로로 읽는다."""
    path = Path(__file__).resolve().parent.parent / "D6" / "robot_io.py"
    if not path.exists():
        raise SystemExit("code/D6/robot_io.py가 없습니다. git pull로 code 폴더를 다시 받으세요.")
    spec = importlib.util.spec_from_file_location("robot_io", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["robot_io"] = module
    spec.loader.exec_module(module)
    return module


rio = load_robot_io()


def xyz(pose) -> tuple[float, float, float]:
    return (pose.x_mm, pose.y_mm, pose.z_mm)


def room_mm() -> float:
    """가장 최근 사진에서 물체를 찾아, 처음 자리에서 카메라와 가장 높은 물체 사이의 거리(mm)를 구한다."""
    floor = cv2.imread(str(CAP / "floor_depth.tiff"), cv2.IMREAD_UNCHANGED)
    shots = sorted(CAP.glob("depth_*.tiff"))
    if floor is None or not shots:
        how = "python 0_make_sample.py" if PRACTICE else "1_capture_shots.py"
        raise SystemExit(f"{CAP.as_posix()}에 floor_depth.tiff, depth_*.tiff가 없습니다. code/D3 폴더에서 실행했는지 보고, {how}를 먼저 실행하세요.")
    depth = cv2.imread(str(shots[-1]), cv2.IMREAD_UNCHANGED)
    objects, _ = fo.find_objects(floor, depth)
    floor_mm = float(np.median(floor[floor > 0]))  # 카메라에서 바닥까지 거리
    tallest = max((o["height"] for o in objects), default=0.0)
    print(f"{shots[-1].name}: 물체 {len(objects)}개, 가장 높은 물체 {tallest:.1f} mm, 카메라에서 바닥까지 {floor_mm:.0f} mm")
    return floor_mm - tallest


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


def open_view():
    """시뮬레이션 창을 준비한다. open3d나 로봇 모델 파일이 없으면 None이고, 나머지 기능은 그대로 된다."""
    if not rv.MODEL_PATH.exists():
        print("robot_model/hcr3a.npz가 없어 시뮬레이션 창을 띄우지 않습니다. git pull로 code 폴더를 다시 받으세요.")
        return None
    if importlib.util.find_spec("open3d") is None:
        print("open3d가 없어 시뮬레이션 창을 띄우지 않습니다(설치: python -m pip install open3d).")
        return None
    rv.SHOW = SIM_WINDOW
    return rv.Preview(REAL or CHECK)


def show_model(robot) -> None:
    """로봇이 준 관절값과 플랜지를 보여 주고, 화면 속 로봇 모델이 이 로봇과 맞으면 지금 자세를 창으로 띄운다."""
    view = open_view()
    try:
        joints, flange = robot.joints_deg(), robot.flange_pose()
    except rio.SafetyError as e:
        print(f"관절값과 플랜지를 읽지 못해 시뮬레이션 모델을 확인하지 않습니다: {e}")
        return
    print(f"관절값: ({', '.join(f'{a:.2f}' for a in joints)})°")
    print(f"플랜지: X {flange.x_mm:.1f}  Y {flange.y_mm:.1f}  Z {flange.z_mm:.1f} mm  자세 {tuple(round(a, 1) for a in flange.rotation_deg)}°")
    if view is None:
        return
    gap = rv.model_gap(view.dh, joints, rv.pose6(flange))
    print(rv.gap_text(gap))
    if not rv.gap_ok(gap):
        print("모델이 이 로봇과 맞지 않습니다. 위 세 줄(관절값, 플랜지, 차이)을 강사에게 알리세요.")
        return
    view.show_now(robot, "지금 자세: 실습실 로봇에서 읽은 관절값으로 그린 화면 속 로봇")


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
        show_model(robot)
    finally:
        robot.close()


def first_pose(robot):
    """처음 자리(사진을 찍은 자리). 실습실 로봇은 robot_start.json에 적어 두고, 빈 작업대 사진이 그보다 새것이면 지금 자리로 새로 잡는다."""
    now = robot.tool_pose()
    if not REAL:
        return now
    if START_PATH.exists() and START_PATH.stat().st_mtime >= (CAP / "floor_depth.tiff").stat().st_mtime:
        saved = json.loads(START_PATH.read_text(encoding="utf-8"))
        return rio.Pose(saved["x_mm"], saved["y_mm"], saved["z_mm"], now.rotation_deg)
    START_PATH.write_text(json.dumps({"x_mm": now.x_mm, "y_mm": now.y_mm, "z_mm": now.z_mm}), encoding="utf-8")
    return now


def read_offset(line: str) -> tuple[float, ...] | None:
    """「0 0 -50」이나 「0 0 -50 0 0 10」 같은 입력을 (dx, dy, dz, drx, dry, drz)로 바꾼다. 숫자 셋이나 여섯이 아니면 None."""
    try:
        values = [float(part) for part in line.replace(",", " ").split()]
    except ValueError:
        return None
    if len(values) not in (3, 6) or not all(math.isfinite(v) for v in values):
        return None
    return tuple(values + [0.0] * (6 - len(values)))


def wrap(angle: float) -> float:
    """각도를 -180° 초과 180° 이하로 고친다."""
    angle = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if angle == -180.0 else angle


def turned(start, target) -> float:
    """두 자세의 rx, ry, rz 가운데 가장 많이 다른 값(°)."""
    return max(abs(wrap(b - a)) for a, b in zip(start.rotation_deg, target.rotation_deg))


def pose_at(start, dx: float, dy: float, dz: float, drx: float = 0.0, dry: float = 0.0, drz: float = 0.0):
    """start에서 (dx, dy, dz) mm 옮기고, 자세 숫자 rx ry rz에 (drx, dry, drz)°를 더한 자리."""
    rx, ry, rz = start.rotation_deg
    return rio.Pose(start.x_mm + dx, start.y_mm + dy, start.z_mm + dz, (wrap(rx + drx), wrap(ry + dry), wrap(rz + drz)))


def why_not_turn(first, now, target) -> str | None:
    """target의 자세로 돌리면 안 되는 이유. 돌려도 되면 None."""
    step = turned(now, target)
    if step == 0:
        return None
    if REAL and not REAL_EXTRA:
        return "실습실 로봇에서는 자세를 돌리지 않습니다. 숫자 셋(dx dy dz)만 입력하세요."
    if step > TURN_STEP_MAX_DEG + TURN_MIN_DEG:
        return f"한 번에 돌리는 각도가 {step:.1f}°입니다. {TURN_STEP_MAX_DEG:g}° 이하로 줄이세요."
    away = turned(first, target)
    if away > TURN_RANGE_MAX_DEG + TURN_MIN_DEG:
        return f"목표 자세가 처음 자세에서 {away:.1f}° 돕니다. 처음 자세에서 {TURN_RANGE_MAX_DEG:g}° 안에서만 돌립니다."
    return None


def why_not(first, now, target, room: float) -> str | None:
    """target으로 가면 안 되는 이유. 가도 되면 None."""
    step = math.dist(xyz(now), xyz(target))
    if step == 0 and turned(now, target) == 0:
        return "값이 모두 0입니다."
    if step > STEP_MAX_MM + SLIP_MM:
        return f"한 번에 가는 거리가 {step:.1f} mm입니다. {STEP_MAX_MM:g} mm 이하로 줄이세요."
    away = math.dist(xyz(first), xyz(target))
    if away > RANGE_MAX_MM + SLIP_MM:
        return f"목표 자리가 처음 자리에서 {away:.1f} mm입니다. 처음 자리에서 {RANGE_MAX_MM:g} mm 안에서만 움직입니다."
    clear = room - max(0.0, first.z_mm - target.z_mm)
    if clear < CLEAR_MM:
        return f"목표 자리에서 카메라와 가장 높은 물체 사이가 {clear:.0f} mm로 {CLEAR_MM:g} mm보다 가깝습니다."
    return why_not_turn(first, now, target)


def limits_between(now, target):
    """지금 자리와 목표 자리를 잇는 상자 안만 허용한다. 그 밖의 목표는 move_to()가 거부한다."""
    box = [tuple(sorted(pair)) for pair in zip(xyz(now), xyz(target))]
    return rio.Limits(
        practice=not REAL,
        ip=ROBOT_IP,
        z_min_mm=box[2][0] - TOL_MM,
        workspace_mm=tuple((low - TOL_MM, high + TOL_MM) for low, high in box),
        speed_max_mm_s=SPEED_MAX_MM_S,
        timeout_s=TIMEOUT_S,
        tool_rotation_deg=now.rotation_deg,
    )


def move(robot, target, show: bool = True) -> bool:
    """지금 자리에서 target으로 한 번 간다. 먼저 화면 속 로봇으로 보여 주고(show), 실습실 로봇은 확인을 받는다. 취소하면 False."""
    now = robot.tool_pose()
    if turned(now, target) > TURN_MIN_DEG and (REAL or VIEW):
        return turn_move(robot, now, target, show)
    step = math.dist(xyz(now), xyz(target))
    turn = f", 자세 ({', '.join(f'{a:.1f}' for a in target.rotation_deg)})°" if turned(now, target) else ""
    speed = speed_for(robot, now, target)
    print(f"목표 자리 X {target.x_mm:.1f} Y {target.y_mm:.1f} Z {target.z_mm:.1f}{turn}, 가는 거리 {step:.1f} mm, 예상 {step / speed:.1f} s")
    if speed < SPEED_MM_S:
        print(f"관절이 빨리 도는 길이라 속도를 {speed:.1f} mm/s로 낮춥니다(관절 속도 {JOINT_FAST_DEG_S:g} °/s 이하).")
    if show and VIEW:
        VIEW.show_line(robot, target, "시뮬레이션: 지금 자리에서 목표 자리까지 직선 이동")
    if REAL and not confirmed():
        print("취소했습니다. 로봇은 움직이지 않았습니다.")
        return False
    began = time.monotonic()
    rio.move_to(robot, limits_between(now, target), target, speed)
    took = time.monotonic() - began
    now = robot.tool_pose()
    print(f"도착: X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}, 걸린 시간 {took:.1f} s")
    return True

def turn_plan(robot, now, target):
    """자세가 바뀌는 이동을 둘로 나눈 계획. 계산하지 못하면 None(화면 속 로봇을 못 쓰거나 팔이 닿지 않는다).

    (자세는 그대로 두고 자리만 옮긴 곳, 거기까지의 직선 이동 속도 mm/s, 자세를 돌린 뒤의 관절값 °, 가장 많이 도는 관절 번호, 그 각도 °)"""
    moved = rio.Pose(target.x_mm, target.y_mm, target.z_mm, now.rotation_deg)
    found = VIEW.plan_paths(robot, [moved, target], tell=False) if VIEW else None
    if not found or not found[2]:
        return None
    straight, turning = found[0]
    turn = np.abs(np.array(turning[-1]) - np.array(turning[0]))
    return moved, speed_on(straight, math.dist(xyz(now), xyz(moved))), tuple(float(a) for a in turning[-1]), int(turn.argmax()) + 1, float(turn.max())


def turn_run(robot, now, target, plan) -> bool:
    """turn_move의 이동. 실습실 로봇은 자리를 직선 이동으로 옮긴 뒤 자세를 관절 이동으로 돌린다. 자세를 돌리지 못하면 False."""
    moved, speed, goal, _, _ = plan
    if not REAL:  # 연습 로봇은 관절 이동으로 자세를 바꾸지 못한다. 한 번에 옮긴다
        rio.move_to(robot, limits_between(now, target), target, speed)
        return True
    if math.dist(xyz(now), xyz(moved)) > 0:
        rio.move_to(robot, limits_between(now, moved), moved, speed)
        plan = turn_plan(robot, robot.tool_pose(), target)  # 로봇이 실제로 멈춘 자리에서 다시 계산한다
        if plan is None or plan[4] > JOINT_MAX_DEG:
            print("자리는 옮겼지만 자세는 돌리지 않았습니다. 돌린 뒤의 관절값을 다시 계산하지 못했습니다.")
            return False
        goal = plan[2]
    rio.move_joints(robot, limits_between(moved, target), goal, JOINT_SPEED_DEG_S)
    return True


def turn_move(robot, now, target, show: bool) -> bool:
    """자세가 바뀌는 이동. 자리는 직선 이동으로 옮기고, 자세는 관절 이동으로 천천히 돌린다. 움직이지 않았으면 False.

    직선 이동 명령의 속도(mm/s)는 자세가 도는 속도를 정하지 못한다. 관절 이동은 속도를 °/s로 정한다."""
    plan = turn_plan(robot, now, target)
    if plan is None:
        print("움직이지 않습니다. 자세를 돌린 뒤의 관절값을 계산하지 못했습니다(모델이 이 로봇과 맞지 않거나 팔이 닿지 않는 자세). 자세 돌리기는 이 계산이 있어야 합니다.")
        return False
    moved, speed, _, joint, most = plan
    if most > JOINT_MAX_DEG:
        print(f"움직이지 않습니다. 자세를 돌리려면 관절 {joint}의 값이 {most:.1f}° 바뀌어야 합니다. {JOINT_MAX_DEG:g}° 이하일 때만 돌립니다.")
        return False
    step = math.dist(xyz(now), xyz(moved))
    pose = f"자세 ({', '.join(f'{a:.1f}' for a in target.rotation_deg)})°"
    print(f"목표 자리 X {target.x_mm:.1f} Y {target.y_mm:.1f} Z {target.z_mm:.1f}, {pose}, 가는 거리 {step:.1f} mm, 예상 {step / speed + most / JOINT_SPEED_DEG_S:.1f} s")
    print(f"자세는 관절 이동으로 천천히 돌립니다. 가장 많이 도는 관절 {joint}: {most:.1f}°, 속도 {JOINT_SPEED_DEG_S:g} °/s")
    if show and VIEW:
        VIEW.show_line(robot, target, "시뮬레이션: 지금 자리에서 목표 자리까지")
    if REAL and not confirmed():
        print("취소했습니다. 로봇은 움직이지 않았습니다.")
        return False
    began = time.monotonic()
    done = turn_run(robot, now, target, plan)
    took = time.monotonic() - began
    now = robot.tool_pose()
    print(f"도착: X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}, 자세 ({', '.join(f'{a:.1f}' for a in now.rotation_deg)})°, 걸린 시간 {took:.1f} s")
    if REAL and done:
        print(f"목표와의 차이: 자리 {math.dist(xyz(now), xyz(target)):.2f} mm, 자세 {turned(now, target):.2f}°")
    return done


def away_from(first, now) -> str | None:
    """처음 자리로 돌아갈 수 없는 이유. 돌아가도 되면 None."""
    away = math.dist(xyz(first), xyz(now))
    if away < 0.05 and turned(first, now) < 0.05:
        return "이미 처음 자리입니다."
    if away > RANGE_MAX_MM + TOL_MM:
        return f"지금 자리가 처음 자리에서 {away:.1f} mm입니다. 이 프로그램이 옮긴 거리가 아니라서 움직이지 않습니다. 강사를 부르세요."
    return None


def go_home(robot, first) -> None:
    """처음 자리로 직선 이동으로 돌아간다. 멀면 STEP_MAX_MM 이하로 나눠 간다."""
    now = robot.tool_pose()
    reason = away_from(first, now)
    if reason:
        print(reason)
        return
    if VIEW:
        VIEW.show_both(robot, first, None, "시뮬레이션: 처음 자리로 직선 이동(주황). 회색은 관절 이동으로 갈 때의 길", joint_first=False)
    count = max(1, math.ceil(math.dist(xyz(first), xyz(now)) / STEP_MAX_MM))
    for i in range(1, count + 1):
        left = 1 - i / count  # 남은 거리의 비율
        if not move(robot, pose_at(first, (now.x_mm - first.x_mm) * left, (now.y_mm - first.y_mm) * left, (now.z_mm - first.z_mm) * left), show=False):
            return


def why_not_joint(robot, first, first_joints) -> str | None:
    """관절 이동으로 처음 자리에 돌아가면 안 되는 이유. 가도 되면 None."""
    if REAL and not REAL_EXTRA:
        return "실습실 로봇에서는 관절 이동을 쓰지 않습니다. home을 입력하세요."
    if first_joints is None:
        return "처음 자리의 관절값을 모릅니다. home으로 돌아간 뒤 프로그램을 다시 실행하면 그때의 관절값을 처음 자리로 적어 둡니다."
    reason = away_from(first, robot.tool_pose())
    if reason:
        return reason
    joints = robot.joints_deg()
    if not all(math.isfinite(a) for a in joints):  # 연습 로봇은 직선 이동 뒤에 관절값이 없다. 화면 속 로봇에서 구한다
        if REAL:
            return "지금 관절값을 읽지 못해 관절 이동으로 가지 않습니다. home을 입력하세요."
        state = VIEW.read(robot) if VIEW else None
        joints = first_joints if state is None else state[0]
    most = max(abs(a - b) for a, b in zip(joints, first_joints))
    if most > JOINT_MAX_DEG:
        return f"관절이 가장 많이 도는 각도가 {most:.1f}°입니다. {JOINT_MAX_DEG:g}°보다 크면 관절 이동으로 가지 않습니다. home을 입력하세요."
    return None


def joint_move(robot, goal, goal_joints, name: str) -> bool:
    """지금 자리에서 goal_joints(°)로 관절 이동한다. 먼저 화면 속 로봇으로 보여 주고, 실습실 로봇은 확인을 받는다. 취소하면 False."""
    now = robot.tool_pose()
    print(f"{name}의 관절값 ({', '.join(f'{a:.1f}' for a in goal_joints)})°로 관절 이동합니다. 속도 {JOINT_SPEED_DEG_S:g} °/s")
    if VIEW:
        VIEW.show_both(robot, goal, goal_joints, f"시뮬레이션: {name}로 관절 이동(주황). 회색은 직선 이동으로 갈 때의 길", joint_first=True)
    if REAL and not confirmed():
        print("취소했습니다. 로봇은 움직이지 않았습니다.")
        return False
    began = time.monotonic()
    rio.move_joints(robot, limits_between(now, goal), goal_joints, JOINT_SPEED_DEG_S)
    took = time.monotonic() - began
    now = robot.tool_pose()
    print(f"도착: X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}, 걸린 시간 {took:.1f} s")
    return True


def go_home_joint(robot, first, first_joints) -> None:
    """처음 자리로 관절 이동으로 돌아간다. 관절 6개를 처음 자리의 값으로 고르게 돌린다. 끝단이 가는 길은 곧지 않다."""
    reason = why_not_joint(robot, first, first_joints)
    if reason:
        print(reason)
        return
    joint_move(robot, first, first_joints, "처음 자리")


def key_drive(robot, first, room: float) -> None:
    """방향키 창을 띄운다. 키를 한 번 누르면 화면 속 로봇이 KEY_STEP_MM 가고, 이어서 로봇이 같은 만큼 간다."""
    if VIEW is None:
        print("시뮬레이션 창을 쓸 수 없어 방향키 이동을 하지 않습니다.")
        return
    if REAL and not REAL_EXTRA:
        print("실습실 로봇에서는 방향키 이동을 쓰지 않습니다. sample로 실행하면 화면 속 로봇으로 해 볼 수 있습니다.")
        return
    if REAL:
        print(f"방향키를 누를 때마다 다시 묻지 않고 로봇이 {KEY_STEP_MM:g} mm 갑니다. 한 명이 펜던트 비상정지에 손을 올리세요.")
        if not confirmed():
            return
    planned = []

    def plan(direction):
        now = robot.tool_pose()
        target = pose_at(now, *(KEY_STEP_MM * v for v in direction))
        reason = why_not(first, now, target, room) or why_not_arm(robot, target)
        if reason:
            print(f"움직이지 않습니다. {reason}")
            return None
        found = VIEW.line_path(robot, target)
        planned[:] = [now, target, speed_on(found[0], KEY_STEP_MM) if found else SPEED_MM_S]
        return found[0] if found else []

    def act() -> None:
        now, target, speed = planned
        rio.move_to(robot, limits_between(now, target), target, speed)

    VIEW.drive(robot, plan, act, f"방향키 한 번에 {KEY_STEP_MM:g} mm: 좌우 = X, 위아래 = Y, PageUp PageDown = Z")


def demo(robot) -> None:
    """화면 속 로봇으로만 먼 자리까지 직선 이동과 관절 이동을 차례로 보여 준다. 로봇은 움직이지 않는다."""
    if VIEW is None:
        print("시뮬레이션 창을 쓸 수 없습니다.")
        return
    target = pose_at(robot.tool_pose(), *DEMO_OFFSET_MM)
    print(f"화면 속 로봇만 움직입니다. 지금 자리에서 ({', '.join(f'{v:g}' for v in DEMO_OFFSET_MM)}) mm 떨어진 자리로 직선 이동(주황), 관절 이동(회색) 차례로 갑니다.")
    VIEW.show_both(robot, target, None, "시뮬레이션만: 같은 목표로 가는 직선 이동(주황)과 관절 이동(회색)", joint_first=False)


def why_not_demo(robot, first, first_joints, target, room: float) -> str | None:
    """실습실 로봇으로 demo를 하면 안 되는 이유. 해도 되면 None."""
    if not REAL_EXTRA:
        return "실습실 로봇에서는 demo로 움직이지 않습니다. sample로 실행하면 화면 속 로봇으로 볼 수 있습니다."
    if first_joints is None:
        return "처음 자리의 관절값을 모릅니다. home으로 돌아간 뒤 프로그램을 다시 실행하고 demo를 입력하세요."
    now = robot.tool_pose()
    if math.dist(xyz(first), xyz(now)) > 0.5 or turned(first, now) > 0.05:
        return "demo는 처음 자리에서 시작합니다. home으로 돌아간 뒤 demo를 입력하세요."
    return why_not(first, now, target, room)


def demo_real(robot, first, first_joints, room: float) -> None:
    """실습실 로봇이 처음 자리와 목표 자리 사이를 직선 이동으로 한 번, 관절 이동으로 한 번 오간다.

    관절 이동의 목표 관절값은 직선 이동으로 목표 자리에 갔을 때 로봇에서 읽은 값이다. 계산한 값을 쓰지 않는다."""
    target = pose_at(first, *DEMO_REAL_OFFSET_MM)
    reason = why_not_demo(robot, first, first_joints, target, room)
    if reason:
        print(f"움직이지 않습니다. {reason}")
        return
    if VIEW:
        demo(robot)  # 먼저 화면 속 로봇으로 먼 목표의 두 길을 본다. 로봇은 움직이지 않는다
    print(f"이제 실습실 로봇이 처음 자리에서 ({', '.join(f'{v:g}' for v in DEMO_REAL_OFFSET_MM)}) mm 떨어진 자리까지 네 번 움직입니다.")
    print("① 직선 이동으로 목표 자리 ② 직선 이동으로 처음 자리 ③ 관절 이동으로 목표 자리 ④ 관절 이동으로 처음 자리. 움직일 때마다 y를 묻습니다.")
    if not demo_steps(robot, first, first_joints, target):
        print("demo를 멈췄습니다. home을 입력하면 처음 자리로 돌아갑니다.")


def demo_steps(robot, first, first_joints, target) -> bool:
    """demo_real의 네 번 이동. 중간에 취소하거나 관절값이 맞지 않으면 False."""
    if not move(robot, target, show=False):
        return False
    target_joints = tuple(robot.joints_deg())
    most = max(abs(a - b) for a, b in zip(target_joints, first_joints))
    if not most <= JOINT_MAX_DEG:  # 관절값을 읽지 못해 nan이어도 여기서 걸린다
        print(f"목표 자리의 관절값이 처음 자리와 {most:.1f}° 다릅니다. {JOINT_MAX_DEG:g}° 이하일 때만 관절 이동합니다.")
        return False
    print(f"목표 자리의 관절값 ({', '.join(f'{a:.1f}' for a in target_joints)})°. 처음 자리와 가장 많이 다른 관절이 {most:.1f}°")
    if not move(robot, first, show=False):
        return False
    if not joint_move(robot, target, target_joints, "목표 자리"):
        return False
    print(f"관절 이동으로 간 자리와 직선 이동으로 갔던 자리의 차이 {math.dist(xyz(robot.tool_pose()), xyz(target)):.2f} mm")
    return joint_move(robot, first, first_joints, "처음 자리")


def confirmed() -> bool:
    """실습실 로봇을 움직이기 전에 한 번 더 묻는다. y만 「예」다."""
    try:
        return input("이 자리로 움직이려면 y를 입력하고 Enter. 그 밖의 입력은 취소 > ").strip().lower() == "y"
    except EOFError:
        return False


def ask() -> str:
    try:
        return input("dx dy dz > ").strip().lower()
    except EOFError:
        return "q"


def first_joints_of(robot, first):
    """처음 자리의 관절값(°). 로봇이 지금 처음 자리에 있을 때만 안다. 모르면 None."""
    if math.dist(xyz(first), xyz(robot.tool_pose())) > 0.5:
        return None
    joints = robot.joints_deg()
    return tuple(joints) if all(math.isfinite(a) for a in joints) else None


def jog(robot, room: float) -> None:
    """입력을 받을 때마다 한 번씩 간다. q를 입력하면 끝낸다."""
    first = first_pose(robot)
    first_joints = first_joints_of(robot, first)
    commands = {
        "home": lambda: go_home(robot, first),
        "homej": lambda: go_home_joint(robot, first, first_joints),
        "view": lambda: VIEW.show_now(robot, "지금 자세") if VIEW else print("시뮬레이션 창을 쓸 수 없습니다."),
        "keys": lambda: key_drive(robot, first, room),
        "demo": lambda: demo_real(robot, first, first_joints, room) if REAL else demo(robot),
        "plan": lambda: plan_run(robot, first, room),
    }
    print(f"처음 자리 X {first.x_mm:.1f} Y {first.y_mm:.1f} Z {first.z_mm:.1f} mm")
    print(f"옮길 거리 dx dy dz를 mm로 띄어 적고 Enter. 예: 0 0 -50. 한 번에 {STEP_MAX_MM:g} mm까지. home = 처음 자리로, q = 끝내기")
    print("그 밖의 입력: 숫자 여섯(dx dy dz drx dry drz) = 자세도 돌리기, homej = 관절 이동으로 처음 자리로, view = 지금 자세 보기, keys = 방향키로 움직이기, demo = 직선 이동과 관절 이동 견주기")
    print("plan = 경유점 여러 개를 먼저 넣고 확인한 뒤 움직이기, sim dx dy dz = 화면 속 로봇만 보내기(거리 제한 없음), fk q1 … q6 = 관절값으로 끝단 자리 계산(fk만 = 지금 관절값)")
    print(f"jog 관절번호 각도 = 관절 하나만 돌리기(예: jog 1 5 = 관절 1을 5°). 한 번에 {JOG_STEP_MAX_DEG:g}°까지")
    if REAL:
        print("값을 입력하면 목표 자리를 보여 주고 한 번 더 묻습니다. y를 입력하면 로봇이 움직입니다. 로봇 둘레에서 손을 빼고, 한 명이 펜던트 비상정지에 손을 올리세요.")
    while True:
        now = robot.tool_pose()
        print(f"지금 자리 X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}")
        line = ask()
        if line == "q":
            break
        if line.startswith("sim"):
            sim_only(robot, line[3:])
            continue
        if line.startswith("fk"):
            fk_only(robot, line[2:])
            continue
        if line.startswith("jog"):
            joint_jog(robot, first, room, line[3:])
            continue
        if line in commands:
            commands[line]()
            continue
        offset = read_offset(line)
        if offset is None:
            print("숫자 셋을 띄어 적으세요. 예: 0 0 -50")
            continue
        target = pose_at(now, *offset)
        reason = why_not(first, now, target, room) or why_not_arm(robot, target)
        if reason:
            print(f"움직이지 않습니다. {reason}")
            continue
        move(robot, target)
    away = math.dist(xyz(first), xyz(robot.tool_pose()))
    print(f"끝. 처음 자리와 지금 자리의 차이 {away:.2f} mm")
    if away > TOL_MM:
        print("사진을 더 찍기 전에 다시 실행해 home으로 처음 자리에 돌아가세요.")


def read_jog(text: str) -> tuple[int, float] | None:
    """jog 뒤의 글을 (관절 번호 1~6, 돌릴 각도 °)로 바꾼다. 읽지 못하면 None."""
    words = text.split()
    try:
        joint, angle = int(words[0]), float(words[1])
    except (ValueError, IndexError):
        return None
    if len(words) != 2 or not 1 <= joint <= 6 or not math.isfinite(angle) or angle == 0:
        return None
    return joint, angle


def why_not_jog(first, poses, path, room: float) -> str | None:
    """관절 이동으로 지나가는 끝단 자리들(poses)과 그때의 관절값(path)을 따져, 가면 안 되는 이유. 가도 되면 None."""
    step = max(math.dist(xyz(poses[0]), xyz(pose)) for pose in poses)
    if step > STEP_MAX_MM + SLIP_MM:
        return f"끝단이 한 번에 {step:.1f} mm 갑니다. {STEP_MAX_MM:g} mm 이하가 되게 각도를 줄이세요."
    away = max(math.dist(xyz(first), xyz(pose)) for pose in poses)
    if away > RANGE_MAX_MM + SLIP_MM:
        return f"끝단이 처음 자리에서 {away:.1f} mm까지 갑니다. 처음 자리에서 {RANGE_MAX_MM:g} mm 안에서만 움직입니다. 각도를 줄이세요."
    clear = room - max(0.0, first.z_mm - min(pose.z_mm for pose in poses))
    if clear < CLEAR_MM:
        return f"가는 길에서 카메라와 가장 높은 물체 사이가 {clear:.0f} mm로 {CLEAR_MM:g} mm보다 가까워집니다."
    tilt = max(turned(first, pose) for pose in poses)
    if tilt > TURN_RANGE_MAX_DEG + TURN_MIN_DEG:
        return f"끝단의 자세가 처음 자세에서 {tilt:.1f}°까지 돕니다. 처음 자세에서 {TURN_RANGE_MAX_DEG:g}° 안에서만 돌립니다."
    margin = min(min(rv.singular_margin(joints)) for joints in path)
    if margin < SINGULAR_DEG:
        return f"가는 길에서 특이점 여유가 {margin:.1f}°로 {SINGULAR_DEG:g}°보다 작습니다(팔이 거의 다 펴지거나 손목의 두 축이 나란해지는 자세)."
    return None


def pose_of(matrix):
    """4×4 행렬을 robot_io.Pose로 바꾼다."""
    x, y, z, rx, ry, rz = rv.matrix_pose(matrix)
    return rio.Pose(x, y, z, (rx, ry, rz))


def joint_jog(robot, first, room: float, text: str) -> None:
    """관절 하나만 돌린다(jog 관절번호 각도). 돌린 뒤의 끝단 자리를 화면 속 로봇으로 먼저 계산해 검사하고, 관절 이동으로 간다."""
    asked = read_jog(text)
    if asked is None or abs(asked[1]) > JOG_STEP_MAX_DEG:
        print(f"jog 뒤에 관절 번호(1~6)와 돌릴 각도(°)를 띄어 적으세요. 예: jog 1 5. 한 번에 {JOG_STEP_MAX_DEG:g}°까지 됩니다.")
        return
    if REAL and not REAL_EXTRA:
        print("실습실 로봇에서는 관절 이동을 쓰지 않습니다.")
        return
    state = VIEW.read(robot) if VIEW else None
    if state is None:
        print("움직이지 않습니다. 돌린 뒤의 끝단 자리를 계산하지 못합니다(화면 속 로봇을 쓸 수 없거나 모델이 이 로봇과 맞지 않는다).")
        return
    joint, angle = asked
    joints, tool = state
    goal = np.array(joints, dtype=float)
    goal[joint - 1] += angle
    path = rv.joint_path(joints, goal)
    poses = [pose_of(rv.link_frames(VIEW.dh, q)[6] @ tool) for q in path]
    reason = why_not_jog(first, poses, path, room)
    if reason:
        print(f"움직이지 않습니다. {reason}")
        return
    now, target = robot.tool_pose(), poses[-1]
    travel = sum(math.dist(xyz(poses[i]), xyz(poses[i + 1])) for i in range(len(poses) - 1))  # 끝단이 지나가는 길의 길이
    speed = min(JOINT_SPEED_DEG_S, abs(angle) * SPEED_MM_S / travel) if travel > 0 else JOINT_SPEED_DEG_S  # 끝단이 SPEED_MM_S보다 빠르지 않게
    print(f"관절 {joint}: {joints[joint - 1]:.1f}° → {goal[joint - 1]:.1f}°, 속도 {speed:.1f} °/s, 예상 {abs(angle) / speed:.1f} s")
    turn = ", ".join(f"{a:.1f}" for a in target.rotation_deg)
    print(f"계산한 끝단 X {target.x_mm:.1f} Y {target.y_mm:.1f} Z {target.z_mm:.1f}, 자세 ({turn})°, 끝단이 옮겨 가는 거리 {math.dist(xyz(now), xyz(target)):.1f} mm")
    VIEW.show_paths([path], tool, f"시뮬레이션: 관절 {joint}만 {angle:+g}° 돌리기")
    if REAL and not confirmed():
        print("취소했습니다. 로봇은 움직이지 않았습니다.")
        return
    began = time.monotonic()
    if REAL:
        rio.move_joints(robot, limits_between(now, target), tuple(float(a) for a in goal), speed)
    else:  # 연습 로봇은 관절 이동으로 자리를 바꾸지 못한다. 계산한 자리로 바로 옮긴다
        rio.move_to(robot, limits_between(now, target), target, SPEED_MM_S)
        VIEW.joints = goal
    took = time.monotonic() - began
    now = robot.tool_pose()
    print(f"도착: X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}, 자세 ({', '.join(f'{a:.1f}' for a in now.rotation_deg)})°, 걸린 시간 {took:.1f} s")
    if REAL:
        print(f"계산과의 차이: 자리 {math.dist(xyz(now), xyz(target)):.2f} mm, 자세 {turned(now, target):.2f}°")


def read_waypoints(first, now, room: float) -> list:
    """plan: 경유점을 한 줄에 하나씩 받는다. 값은 바로 앞 자리에서 옮길 거리다. 빈 줄이면 입력을 끝낸다."""
    print(f"경유점을 한 줄에 하나씩 입력하세요. 값은 바로 앞 자리에서 옮길 거리(dx dy dz)입니다. 빈 줄 = 입력 끝. {PLAN_MAX}개까지")
    targets = []
    while len(targets) < PLAN_MAX:
        try:
            line = input(f"경유점 {len(targets) + 1} > ").strip()
        except EOFError:
            break
        if not line:
            break
        offset = read_offset(line)
        if offset is None:
            print("숫자 셋을 띄어 적으세요. 예: 0 0 -40. 입력을 끝내려면 빈 줄에서 Enter")
            continue
        before = targets[-1] if targets else now
        target = pose_at(before, *offset)
        reason = "plan에서는 자세를 돌리지 않습니다. 숫자 셋(dx dy dz)만 입력하세요." if turned(before, target) else why_not(first, before, target, room)
        if reason:
            print(f"이 경유점은 넣지 않습니다. {reason}")
            continue
        targets.append(target)
    return targets


def joint_text(path) -> tuple[str, float]:
    """한 구간의 관절값 목록에서 (가장 많이 도는 관절과 특이점 여유를 적은 글, 가장 작은 여유 °)."""
    turns = np.abs(np.array(path[-1]) - np.array(path[0]))
    most = int(turns.argmax())
    elbow, wrist = (min(values) for values in zip(*(rv.singular_margin(joints) for joints in path)))
    return f", 가장 많이 도는 관절 {most + 1}: {turns[most]:.1f}°, 특이점 여유 팔꿈치 {elbow:.0f}° 손목 {wrist:.0f}°", min(elbow, wrist)


def speed_on(path, step: float) -> float:
    """관절값 목록 path를 따라 step mm 갈 때 쓸 속도(mm/s). 관절이 JOINT_FAST_DEG_S보다 빨리 돌지 않게 SPEED_MM_S에서 낮춘다."""
    per_mm = rv.turn_per_mm(path, step)
    return min(SPEED_MM_S, JOINT_FAST_DEG_S / per_mm) if per_mm > 0 else SPEED_MM_S


def speed_for(robot, now, target) -> float:
    """지금 자리에서 target까지 직선 이동할 속도(mm/s). 화면 속 로봇을 못 쓰면 SPEED_MM_S 그대로다."""
    found = VIEW.plan_paths(robot, [target], tell=False) if VIEW else None
    if not found or not found[2]:
        return SPEED_MM_S
    return speed_on(found[0][0], math.dist(xyz(now), xyz(target)))


def why_not_arm(robot, target) -> str | None:
    """화면 속 로봇으로 따져, target까지 곧게 가면 안 되는 이유(팔이 닿지 않는다, 특이점에 가깝다, 관절이 너무 빨리 돈다). 가도 되거나 화면 속 로봇을 못 쓰면 None."""
    found = VIEW.plan_paths(robot, [target], tell=False) if VIEW else None
    if found is None:
        return None
    if not found[2]:
        return "화면 속 로봇의 팔이 그 자리까지 곧게 가지 못합니다(팔이 닿지 않거나 관절이 갑자기 크게 도는 자리). sim dx dy dz로 어디까지 가는지 볼 수 있습니다."
    margin = joint_text(found[0][0])[1]
    if margin < SINGULAR_DEG:
        return f"그 자리로 가는 길에서 특이점 여유가 {margin:.1f}°로 {SINGULAR_DEG:g}°보다 작습니다(팔이 거의 다 펴지거나 손목의 두 축이 나란해지는 자세)."
    step = math.dist(xyz(robot.tool_pose()), xyz(target))
    if step / speed_on(found[0][0], step) > SLOW_MAX_S:
        return f"그 자리로 가는 길에서 관절이 너무 빨리 돕니다. 관절 속도를 {JOINT_FAST_DEG_S:g} °/s 이하로 낮추면 {SLOW_MAX_S:g} s 안에 가지 못합니다. 거리를 줄이거나 다른 방향으로 가세요."
    return None


def plan_table(now, targets, found) -> bool:
    """구간마다 한 줄씩 출력하고, 이 경로로 가도 되는지 판단한다. found는 VIEW.plan_paths()의 결과다(화면 속 로봇을 못 쓰면 None)."""
    paths, _, done = found or ([], None, True)
    margin, total, seconds, longest = 90.0, 0.0, 0.0, 0.0
    for i, target in enumerate(targets):
        step = math.dist(xyz(now), xyz(target))
        text, least = joint_text(paths[i]) if i < len(paths) else ("", 90.0)
        speed = speed_on(paths[i], step) if i < len(paths) else SPEED_MM_S
        slow = f", 속도 {speed:.1f} mm/s로 낮춤" if speed < SPEED_MM_S else ""
        print(f"구간 {i + 1}: 목표 자리 X {target.x_mm:.1f} Y {target.y_mm:.1f} Z {target.z_mm:.1f}, 가는 거리 {step:.1f} mm, 예상 {step / speed:.1f} s{slow}{text}")
        margin, total, seconds, longest, now = min(margin, least), total + step, seconds + step / speed, max(longest, step / speed), target
    if found is None:
        print(f"판단: 화면 속 로봇을 쓸 수 없어 관절 계산과 특이점 판단은 하지 않았습니다. 모두 {total:.1f} mm, 예상 {seconds:.1f} s")
        return True
    if not done:
        reached = math.dist(*(rv.link_frames(VIEW.dh, paths[-1][k])[6][:3, 3] for k in (0, -1)))
        print(f"판단: 구간 {len(paths)}에서 {reached:.0f} mm까지만 곧게 갑니다(팔이 닿지 않거나 관절이 갑자기 크게 도는 자리). 이 경로로 가지 않습니다.")
        return False
    if margin < SINGULAR_DEG:
        print(f"판단: 특이점 여유가 {margin:.1f}°로 {SINGULAR_DEG:g}°보다 작습니다. 특이점에 가까워 이 경로로 가지 않습니다.")
        return False
    if longest > SLOW_MAX_S:
        print(f"판단: 관절 속도를 {JOINT_FAST_DEG_S:g} °/s 이하로 낮추면 {SLOW_MAX_S:g} s 안에 가지 못하는 구간이 있습니다. 이 경로로 가지 않습니다.")
        return False
    print(f"판단: 구간 {len(targets)}개 모두 통과. 모두 {total:.1f} mm, 예상 {seconds:.1f} s, 특이점 여유 {margin:.0f}° (기준 {SINGULAR_DEG:g}° 이상)")
    return True


def plan_moves(robot, first, targets, room: float) -> bool:
    """경유점을 차례로 직선 이동한다. 구간마다 지금 자리에서 다시 검사한다. 중간에 멈추면 False."""
    began = time.monotonic()
    for i, target in enumerate(targets, 1):
        now = robot.tool_pose()
        reason = why_not(first, now, target, room) or why_not_arm(robot, target)
        if reason:
            print(f"구간 {i}에서 멈춥니다. {reason}")
            return False
        if REAL and not REAL_EXTRA and not confirmed():  # 직선 이동만 쓰는 설정에서는 구간마다 묻는다
            print(f"구간 {i}에서 취소했습니다.")
            return False
        rio.move_to(robot, limits_between(now, target), target, speed_for(robot, now, target))
        now = robot.tool_pose()
        print(f"구간 {i} 도착: X {now.x_mm:.1f} Y {now.y_mm:.1f} Z {now.z_mm:.1f}, 지금까지 {time.monotonic() - began:.1f} s")
    return True


def plan_run(robot, first, room: float) -> None:
    """경유점 여러 개를 먼저 받아 경로를 검사하고, 화면 속 로봇으로 보여 준 뒤, 확인을 받아 차례로 움직인다."""
    now = robot.tool_pose()
    targets = read_waypoints(first, now, room)
    if not targets:
        print("경유점이 없어 plan을 끝냅니다.")
        return
    found = VIEW.plan_paths(robot, targets) if VIEW else None
    passed = plan_table(now, targets, found)
    if found:
        VIEW.show_paths(found[0], found[1], "시뮬레이션: 계획한 경로를 처음부터 끝까지")
    if not passed:
        return
    if REAL and REAL_EXTRA:
        print(f"y를 입력하면 구간 {len(targets)}개를 차례로 움직입니다. 구간마다 다시 묻지 않습니다. 한 명이 펜던트 비상정지에 손을 올리세요.")
        if not confirmed():
            print("취소했습니다. 로봇은 움직이지 않았습니다.")
            return
    if plan_moves(robot, first, targets, room):
        print("경로 끝. 마지막 줄의 「지금까지」가 걸린 시간입니다. 위 「판단」 줄의 예상과 견주세요.")


def sim_only(robot, text: str) -> None:
    """화면 속 로봇만 지금 자리에서 dx dy dz만큼 곧게 보내 본다. 거리 제한이 없고, 로봇은 움직이지 않는다."""
    offset = read_offset(text)
    if VIEW is None or offset is None:
        print("sim 뒤에 숫자 셋을 띄어 적으세요. 예: sim 200 0 0" if VIEW else "시뮬레이션 창을 쓸 수 없습니다.")
        return
    now = robot.tool_pose()
    target = pose_at(now, *offset)
    found = VIEW.plan_paths(robot, [target])
    if found is None:
        return
    print("화면 속 로봇만 움직입니다. 로봇은 움직이지 않습니다.")
    plan_table(now, [target], found)
    VIEW.show_paths(found[0], found[1], "시뮬레이션만: 화면 속 로봇이 곧게 갈 수 있는 데까지")


def fk_start(robot, dh):
    """fk가 쓸 (지금 관절값 또는 None, 플랜지에서 본 끝단, 창을 띄워도 되는지). 실습실 로봇은 로봇이 준 값을 읽는다."""
    if not REAL:
        now = rv.practice_joints(dh, robot.tool_pose(), VIEW.joints if VIEW else None)
        return now, np.eye(4), now is not None
    try:
        joints, flange = robot.joints_deg(), rv.pose6(robot.flange_pose())
    except rio.SafetyError as e:
        joints, flange = (math.nan,), None
        print(f"로봇에서 관절값과 플랜지를 읽지 못했습니다: {e}")
    if flange is None or not all(math.isfinite(a) for a in (*joints, *flange)):
        print("지금 관절값을 몰라 끝단 대신 플랜지 자리를 계산합니다.")
        return None, np.eye(4), True
    tool = np.linalg.inv(rv.pose_matrix(flange)) @ rv.pose_matrix(rv.pose6(robot.tool_pose()))
    gap = rv.model_gap(dh, joints, flange)
    if not rv.gap_ok(gap):
        print(rv.gap_text(gap))
        print("모델이 이 로봇과 달라, 아래 계산은 실제 로봇과 그만큼 다릅니다. 창은 띄우지 않습니다.")
    return np.array(joints), tool, rv.gap_ok(gap)


def fk_only(robot, text: str) -> None:
    """관절값(°) 여섯으로 끝단 자리를 계산해 보여 준다(FK). 값이 없으면 지금 관절값으로 계산한다. 로봇은 움직이지 않는다."""
    try:
        asked = [float(word) for word in text.split()]
    except ValueError:
        asked = [math.nan]
    if len(asked) not in (0, 6) or not all(math.isfinite(a) for a in asked):
        print("fk 뒤에 관절값(°) 여섯을 띄어 적으세요. fk만 입력하면 지금 관절값으로 계산합니다.")
        return
    if not rv.MODEL_PATH.exists():
        print("robot_model/hcr3a.npz가 없어 계산하지 못합니다. git pull로 code 폴더를 다시 받으세요.")
        return
    dh = VIEW.dh if VIEW else rv.load_dh()
    now, tool, draw = fk_start(robot, dh)
    if now is None and not asked:
        print("fk 뒤에 관절값(°) 여섯을 띄어 적으면 그 값으로 계산합니다.")
        return
    joints = np.array(asked) if asked else now
    end = rv.link_frames(dh, joints)[6] @ tool
    x, y, z, rx, ry, rz = (round(v, 1) + 0.0 for v in rv.matrix_pose(end))  # + 0.0: -0.0을 0.0으로
    elbow, wrist = rv.singular_margin(joints)
    print("계산만 합니다. 로봇은 움직이지 않습니다.")
    print(f"관절값 ({', '.join(f'{a:.1f}' for a in joints)})°")
    print(f"→ 끝단 X {x:.1f} Y {y:.1f} Z {z:.1f} mm, 자세 ({rx:.1f}, {ry:.1f}, {rz:.1f})°")
    print(f"특이점 여유: 팔꿈치 {elbow:.1f}°, 손목 {wrist:.1f}°" + (f" → {SINGULAR_DEG:g}°보다 작습니다" if min(elbow, wrist) < SINGULAR_DEG else ""))
    if asked and now is not None:
        turned = np.abs(joints - now)
        print(f"지금 자세에서 가장 많이 도는 관절: 관절 {int(turned.argmax()) + 1}, {turned.max():.1f}°")
    if REAL and not asked:
        said = robot.tool_pose()
        print(f"로봇이 알려 준 끝단 X {said.x_mm:.1f} Y {said.y_mm:.1f} Z {said.z_mm:.1f} mm. 계산과의 차이 {math.dist(end[:3, 3], xyz(said)):.1f} mm")
    if VIEW and draw:
        VIEW.show_paths([rv.joint_path(joints if now is None else now, joints)], tool, "FK: 입력한 관절값의 자세 (화면 속 로봇만)")


def practice_robot():
    """연습 로봇. 처음 자리의 관절값을 화면 속 로봇에서 구해 넣어, 관절 이동으로 처음 자리에 돌아갈 수 있게 한다."""
    start = rio.PRACTICE_HOME_POSE
    joints = rv.practice_joints(rv.load_dh(), start) if rv.MODEL_PATH.exists() else None
    if joints is None:
        return rio.FakeRobot()
    limits = dataclasses.replace(limits_between(start, start), home_joints_deg=tuple(float(a) for a in joints), home_pose=start)
    return rio.FakeRobot(limits)


def main() -> None:
    global VIEW
    if CHECK:
        show_state()
        return
    if REAL and PRACTICE:
        raise SystemExit("real은 우리 조 사진으로만 실행합니다. sample을 빼고 python 7_robot_move.py real로 실행하세요.")
    room = room_mm()
    if REAL:
        robot = open_real(True)
    else:
        print("연습 로봇으로 실행합니다. 실습실 로봇은 움직이지 않습니다.")
        robot = practice_robot()
    VIEW = open_view()
    try:
        jog(robot, room)
    except rio.SafetyError as e:
        raise SystemExit(f"멈춤: {e}") from None
    finally:
        robot.close()


if __name__ == "__main__":
    main()
