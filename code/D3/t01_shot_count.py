"""D3 t01 — 클래스마다 모을 contour 수로 찍을 사진 장수를 계산한다. README 실습 2의 장수 식이다.

실행: python t01_shot_count.py
"""

import math

classes = 3  # 클래스 수
per_class = 32  # 클래스마다 모을 contour 수 (칠판의 목표 개수 TARGET_PER_CLASS의 예)
per_shot = 5  # 한 장에 놓는 물체 수
need = classes * per_class

# TODO(빈칸): need개를 per_shot개씩 나눈 값(/). math.ceil이 소수를 올려서, 남는 물체가 있으면 한 장 더 찍는 장수가 된다.
shots = math.ceil(need/per_shot)
print("모을 덩어리:", need)
print("필요한 장수:", shots)
print("놓는 자리 수:", shots * per_shot)
