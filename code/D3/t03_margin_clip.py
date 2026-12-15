"""D3 t03 — contour 둘레에 여유를 더하되 사진 밖으로 나가지 않게 자른다. 2_crop_blobs.py의 x0~y1 계산이다.

실행: python t03_margin_clip.py
"""

MARGIN = 10  # px
rows, cols = 100, 120  # 사진 크기 (높이, 너비)

# (x, y, w, h): contour를 감싸는 사각형
for x, y, w, h in [(50, 40, 30, 20), (3, 2, 30, 20), (100, 80, 20, 20)]:
    x0, y0 = max(x - MARGIN, 0), max(y - MARGIN, 0)
    y1 = min(y + h + MARGIN, rows)  # 아래 끝: MARGIN을 더하되 rows를 넘지 않는다
    # TODO(빈칸): 오른쪽 끝. 위 y1과 같은 식으로 MARGIN을 더하되 cols를 넘지 않는다.
    x1 = min(x+w+MARGIN, cols)
    print(f"x {x0}~{x1}, y {y0}~{y1}")
