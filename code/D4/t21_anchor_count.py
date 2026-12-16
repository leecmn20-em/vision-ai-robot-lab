"""D4 t21 — 사진 한 장에 앵커가 몇 개 깔리는지 센다. 2e_rpn_proposals.py가 화면에 내는 앵커 합계와 같은 계산이다.

실행: python t21_anchor_count.py
"""

import math

H, W = 1024, 1280  # 카메라 사진 크기 (세로, 가로)
MIN_SIZE = 800  # 모델이 짧은 변을 이 크기로 맞춘다
scale = MIN_SIZE / min(H, W)
h, w = round(H * scale), round(W * scale)
h, w = math.ceil(h / 32) * 32, math.ceil(w / 32) * 32  # 32의 배수가 되게 여백을 채운다
print(f"모델에 넣는 크기 {h}×{w}")
RATIOS = 3  # 자리마다 앵커 비율 0.5, 1, 2
total = 0
for level, stride in zip(["0", "1", "2", "3", "pool"], [4, 8, 16, 32, 64]):
    fh, fw = math.ceil(h / stride), math.ceil(w / stride)  # 특징 맵 크기: 한 칸이 stride px
    # TODO(빈칸): 이 단계의 앵커 수 = 특징 맵 칸 수 × 자리마다 비율 수
    count = ____
    total += count
    print(f"단계 {level:>4}: {fh}×{fw} × {RATIOS} = {count:,}")
print(f"앵커 합계 {total:,}개")
