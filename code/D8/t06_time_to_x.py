"""D8 t06 — 시간(s)을 그림의 가로 좌표(px)로 바꾼다. 1a_do_timeline_png.py가 도착 시각과 DO 구간을 그리는 식이다.

실행: python t06_time_to_x.py
"""

LEFT = 70  # 그림 왼쪽 여백 (px). 0 s가 이 좌표에 온다
WIDTH = 900  # 0 s부터 total s까지의 가로 길이 (px)
total = 51.9  # 그림의 가로 끝에 오는 시각 (s)
events = {"DO 켬": 8.0, "DO 끔": 43.3}  # 연습 장면의 DO를 켠·끈 시각 (s)

xs = {}
for name, t in events.items():
    # TODO(빈칸): 가로 좌표 = 왼쪽 여백 + 시각 ÷ 전체 시간 × 가로 길이. int()로 정수 px로 만든다
    xs[name] = ____
    print(f"{name} {t:.1f} s → x {xs[name]} px")
print(f"DO 켜진 구간의 가로 길이 {xs['DO 끔'] - xs['DO 켬']} px (1 s = {WIDTH / total:.1f} px)")
