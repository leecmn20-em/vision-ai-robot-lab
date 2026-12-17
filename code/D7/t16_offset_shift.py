"""D7 t16 — D6 보정은 모든 회의 어긋남을 같은 값만큼 옮긴다. 평균은 0 쪽으로 옮겨 가고 흩어짐(표준편차)은 그대로다. 4b_offset_effect.py가 이 계산으로 보정 끈 어긋남을 추정한다.

실행: python t16_offset_shift.py
- 보정 켠 어긋남 = 보정 끈 어긋남 + dx_mm (목표를 dx_mm 옮기면 끝단도 그만큼 옮겨 간다).
"""

import statistics

OFFSET_DX_MM = -4.52  # D6 offset.json의 dx_mm (연습 값)
off_dx = [5.32, 4.12, 5.62, 3.02, 5.12]  # 보정을 끈 5회 X 어긋남(mm). 연습 값이다(자로 잰 값이 아니다)

# TODO(빈칸): 회마다 보정 켠 어긋남 = 보정 끈 어긋남 v에 보정 dx_mm를 더한 값이다. 보정 값이 든 이름을 쓴다.
on_dx = [v + ____ for v in off_dx]

for label, values in (("보정 끈", off_dx), ("보정 켠", on_dx)):
    print(f"{label}: 평균 {statistics.fmean(values):+.2f} mm, 표준편차 {statistics.pstdev(values):.2f} mm, 가장 큰 회 {max(values, key=abs):+.2f} mm")
