"""D2 t09 — 면적이 MIN_AREA보다 작은 덩어리는 버린다.

실행: python t09_min_area.py
"""

areas = [551.0, 1131.0, 16.0, 480.0]  # 덩어리 면적 (px)
MIN_AREA = 500

kept = []
for area in areas:
    # TODO(빈칸): 면적이 MIN_AREA보다 작으면 건너뛴다.
    if area<MIN_AREA:
        continue
    kept.append(area)
print("남긴 면적:", kept)
print("버린 개수:", len(areas) - len(kept))
