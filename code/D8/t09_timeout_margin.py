"""D8 t09 — 가장 긴 구간이 제한 시간(timeout_s)보다 몇 배 짧은지 구하고, 로봇이 예상보다 느려질 때 어디서 멈추는지 본다.

실행: python t09_timeout_margin.py
- 움직이기 전 검사(D7 check_path)는 구간 예상 시간(거리 ÷ 속도)이 timeout_s보다 길면 막는다. 움직이는 중에는 D6 robot_io가 구간마다 timeout_s 안에 도착했는지 본다
- DO를 바꾼 뒤 기다리는 시간(GRIP_WAIT_S)은 어느 구간에도 들어 있지 않아 이 검사에 걸리지 않는다
"""

TIMEOUT_S = 60.0  # 연습 robot.json의 timeout_s
SPEED = 20.0  # mm/s
legs_mm = [157.7, 157.7, 393.7, 140.0, 140.0]  # 경로 표 2~6번 구간 거리 (mm)
legs_s = [mm / SPEED for mm in legs_mm]
longest = max(legs_s)
print(f"가장 긴 구간 {longest:.1f} s (4번), 제한 시간 {TIMEOUT_S:.0f} s")
# TODO(빈칸): 가장 긴 구간이 예상의 몇 배까지 느려져도 제한 시간 안인가. 제한 시간 ÷ 가장 긴 구간 시간
margin = ____
print(f"예상보다 {margin:.2f}배까지 느려져도 통과")
for slow in (1.0, 2.0, 3.0, 3.1):
    print(f"  {slow:g}배 느리면 가장 긴 구간 {longest * slow:.1f} s → {'통과' if longest * slow <= TIMEOUT_S else '멈춤'}")
