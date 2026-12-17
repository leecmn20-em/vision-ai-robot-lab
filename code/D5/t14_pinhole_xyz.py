"""D5 t14 — 사진 속 위치 u와 Z로 카메라 기준 X(mm)를 구하고, Z나 fx가 틀렸을 때 X가 얼마나 움직이는지 본다. 2d_cam_xyz.py와 같은 식이다.

실행: python t14_pinhole_xyz.py
- X = (u − cx)·Z / fx. 사진 가운데(u = cx)는 X가 0이고, 가운데에서 멀수록 같은 Z·fx 오차가 X를 더 많이 옮긴다.
"""

fx = 1811.6  # 내부 파라미터 (px). NANO-GL 실측 초점거리
cx = 640.0  # 사진 가운데 가정값 (px)
Z = 330.0  # 세 점 모두 같은 Z (mm)


def cam_x(u, z, f):
    """사진 위치 u(px)와 Z(mm)를 카메라 기준 X(mm)로 바꾼다. f는 초점거리 fx(px)다."""
    # TODO(빈칸): X를 구하는 식을 쓴다. u, cx, z, f를 쓴다.
    # 사용법: 괄호 ( )로 묶어 곱셈 *, 나눗셈 /을 쓴다. 예: (10 - 4) * 3 / 2는 9.0
    return ____


for name, u in [("사진 가운데", 640), ("가운데에서 300 px", 940), ("가장자리", 1240)]:
    x = cam_x(u, Z, fx)
    dz = cam_x(u, Z + 1, fx) - x  # Z가 1 mm 크게 잰 경우 X가 옮겨 가는 양
    dfx = cam_x(u, Z, fx * 1.01) - x  # fx가 1% 크게 잡힌 경우
    print(f"{name} (u={u}): X {x:6.1f} mm   Z+1 mm → {dz:+.3f} mm   fx+1% → {dfx:+.2f} mm")
