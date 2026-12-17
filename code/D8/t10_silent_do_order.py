"""D8 t10 — 「완주」로 적혔는데 DO를 끈 경유점이 켠 경유점보다 앞이라 틀린 줄을 찾고, 멈춘 줄은 단계별로 센다.

실행: python t10_silent_do_order.py
- 멈춘 줄은 run_log.csv의 결과 열이 「n단계 이름」이라서 세면 된다. 틀린 값으로 끝난 줄은 결과가 「완주」라 값을 직접 읽어야 알 수 있다
"""

runs = [  # (시각, 결과, DO를 켠 경유점, DO를 끈 경유점). 켠·끈 번호는 pick_place_log.csv의 do_on_waypoint, do_off_waypoint
    ("10:01", "완주", 2, 5),
    ("10:03", "완주", 3, 2),
    ("10:05", "2단계 검출", 0, 0),
    ("10:07", "4단계 모션+DO", 0, 0),
    ("10:09", "완주", 2, 5),
    ("10:11", "2단계 검출", 0, 0),
]
stops = {}
silent = []
for when, result, on_n, off_n in runs:
    if result != "완주":
        stops[result] = stops.get(result, 0) + 1
        continue
    # TODO(빈칸): 이 줄이 틀렸으면 True. DO를 끈 경유점(off_n)이 켠 경유점(on_n)보다 앞이면 틀렸다.
    # 사용법: 두 수를 < 로 견주면 True나 False가 나온다. 예: 2 < 3은 True
    wrong = ____
    if wrong:
        silent.append(when)
print("멈춘 줄:", ", ".join(f"{k} {v}건" for k, v in stops.items()))
print(f"완주로 끝났지만 틀린 줄: {len(silent)}건 ({', '.join(silent)})")
