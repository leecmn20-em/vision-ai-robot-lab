"""D7 t13 — 로봇은 출발하면서 속도를 서서히 올리고 도착 앞에서 서서히 줄인다. 그 시간까지 넣으면 구간 시간이 거리 ÷ 속도보다 길다. 2b_speed_sweep.py가 쓰는 식이다.

실행: python t13_ramp_seconds.py
- 가속도 A(mm/s²)로 속도 v까지 올리고 같은 가속도로 줄이는 사다리꼴 속도를 가정한다. 올리는 데 v/A 초, 거리 v²/(2A) mm가 든다. 줄일 때도 같다.
- 거리가 v²/A보다 짧으면 v까지 못 올리고 올리다가 바로 줄인다(삼각형). 이때 시간은 2·√(거리 ÷ A)다.
- A는 연습용 가정값이다. 실습실 로봇의 값이 아니다.
"""

A = 10.0  # 가정: 가속도(mm/s²)
V = 20.0  # 구간 속도(mm/s)


def ramp_seconds(distance, v, a):
    """가속·감속 시간까지 넣은 구간 시간(s)."""
    if distance >= v * v / a:  # v까지 올릴 수 있는 거리
        # TODO(빈칸): 일정 속도로 간 시간 + 올리고 줄이느라 늘어난 시간. 거리 ÷ 속도에 v/a를 더한다
        return ____
    return 2 * (distance / a) ** 0.5


for name, distance in [("2번 집는 높이", 157.7), ("4번 놓을 곳 위", 390.3), ("짧은 구간", 10.0)]:
    plain = distance / V
    ramped = ramp_seconds(distance, V, A)
    print(f"{name} {distance:5.1f} mm: 거리÷속도 {plain:4.1f} s, 가속·감속 포함 {ramped:4.1f} s ({ramped - plain:+.1f} s)")
