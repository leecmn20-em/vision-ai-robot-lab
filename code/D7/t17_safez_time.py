"""D7 t17 — SAFE_Z_MM을 올리면 위아래로 오가는 4구간(2, 3, 5, 6번)의 거리가 늘어 예상 시간이 늘어난다. 5b_safez_tradeoff.py가 이 식으로 표를 만든다.

실행: python t17_safez_time.py
- 위아래 4구간의 시간 = 2 × (SAFE_Z − 집는 높이 Z) ÷ 속도 + 2 × (SAFE_Z − 놓는 높이 Z) ÷ 속도 (t04의 거리 ÷ 속도).
- 4번 구간은 SAFE_Z 높이에서 수평으로 가니 SAFE_Z를 바꿔도 시간이 같다.
"""

NEAR_MM_S = 20.0  # 위아래 구간 속도
PICK_Z_MM = 42.3  # 2번 집는 높이 Z (연습 값, t01과 같다)
PLACE_Z_MM = 60.0  # 5번 놓는 높이 Z (연습 값, t01과 같다)
HORIZONTAL_S = 19.7  # 4번 구간 예상 시간 (연습 값, t04와 같다)

previous = None
for safe_z in (200.0, 250.0, 300.0):
    # TODO(빈칸): 위아래 4구간 시간(s) = 집는 쪽 위아래 2구간 + 놓는 쪽 위아래 2구간. 거리를 구한 뒤 NEAR_MM_S로 나눈다.
    vertical_s = ____
    total = vertical_s + HORIZONTAL_S
    change = "" if previous is None else f"  (앞 값보다 +{total - previous:.1f} s)"
    print(f"SAFE_Z_MM {safe_z:.0f} mm: 위아래 {vertical_s:.1f} s + 4번 {HORIZONTAL_S} s = {total:.1f} s{change}")
    previous = total
