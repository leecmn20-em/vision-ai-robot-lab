"""D2 t08 — 맞붙은 물체 두 개는 덩어리 하나로 나온다.

실행: python t08_touching.py
"""

import cv2
import numpy as np

mask = np.zeros((60, 100), np.uint8)
cv2.rectangle(mask, (10, 10), (39, 49), 255, -1)
cv2.rectangle(mask, (40, 10), (69, 49), 255, -1)  # 바로 옆에 붙은 물체

def check(mask):
    n = len(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])  # 덩어리 개수
    # TODO(빈칸): 물체는 2개인데 덩어리가 2개보다 적으면 True인 조건을 쓴다.
    if n<2:
        return f"덩어리 {n}개: 붙었다"
    return f"덩어리 {n}개: 나눠졌다"


print("붙였을 때:", check(mask))
mask[:, 40] = 0  # 사이에 1 px 틈
print("1 px 틈:", check(mask))
