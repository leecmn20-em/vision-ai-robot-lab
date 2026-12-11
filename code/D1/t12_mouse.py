"""D1 t12 — 창을 클릭하면 그 자리의 (u, v)를 출력한다.

실행: python t12_mouse.py
조작: 왼쪽 클릭 = 좌표 출력, q 또는 Esc = 종료
"""

import cv2
import numpy as np

img = np.full((240, 320, 3), 200, np.uint8)


def on_click(event, u, v, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"클릭: u={u}, v={v}")
        cv2.circle(img, (u, v), 4, (0, 0, 255), -1)  # 그리기 함수는 (u, v) 순서


cv2.namedWindow("click")
# TODO(빈칸): "click" 창에서 마우스를 쓰면 on_click이 불리도록 등록한다. cv2.setMouseCallback(창 이름, 함수)를 쓴다.
cv2.setMouseCallback("click", on_click)
while True:
    cv2.imshow("click", img)
    if cv2.waitKey(30) in (ord("q"), 27):
        break
cv2.destroyAllWindows()
