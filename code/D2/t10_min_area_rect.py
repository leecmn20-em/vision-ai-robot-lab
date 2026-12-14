"""D2 t10 — 덩어리 윤곽을 감싸는 가장 작은 회전 사각형을 구한다.

실행: python t10_min_area_rect.py
"""

import cv2

print("돌린 각도 → minAreaRect가 낸 크기와 각도")
for deg in (0, 30, 90):
    points = cv2.boxPoints(((200, 150), (120, 60), deg))  # 120 × 60 사각형을 deg° 돌린 꼭짓점 4개
    (u, v), (w, h), angle = cv2.minAreaRect(points)
    # TODO(빈칸): 입력은 w 120 > h 60인데 w가 h보다 작게 나온 경우의 조건을 쓴다.
    if w<h:
        print(f"{deg:3d}° → 크기 {w:.0f} × {h:.0f}, 각도 {angle:.1f}  (w, h가 바뀌었다)")
    else:
        print(f"{deg:3d}° → 크기 {w:.0f} × {h:.0f}, 각도 {angle:.1f}")
