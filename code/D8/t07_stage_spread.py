"""D8 t07 — 장면마다 잰 단계별 시간에서 단계마다 폭(최대 − 최소)을 구해 가장 흔들린 단계를 찾는다. 2a_stage_spread.py가 쓰는 계산이다.

실행: python t07_stage_spread.py
"""

STAGES = ("촬영", "검출", "좌표변환", "모션+DO")
rows = [  # 장면 0~4의 단계별 시간 4칸 (s). 연습 노트북에서 잰 값 [연습 값: 노트북마다 다르다]
    (0.9, 4.6, 0.2, 1.1),
    (0.8, 4.6, 0.1, 1.1),
    (0.8, 4.2, 0.1, 1.1),
    (0.7, 4.3, 0.1, 1.1),
    (0.8, 4.3, 0.1, 1.1),
]

spreads = []
for i, name in enumerate(STAGES):
    values = [r[i] for r in rows]  # 이 단계의 5장면 시간
    # TODO(빈칸): 폭 = 가장 큰 값 − 가장 작은 값. max(values), min(values)를 쓴다
    spread = ____
    spreads.append(spread)
    print(f"{name}: 최소 {min(values):.1f} 최대 {max(values):.1f} 폭 {spread:.1f} s")
widest = spreads.index(max(spreads))
print(f"폭이 가장 큰 단계: {STAGES[widest]}")
