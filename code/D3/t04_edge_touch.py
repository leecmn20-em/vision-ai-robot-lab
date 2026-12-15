"""D3 t04 — contour가 사진 가장자리에 닿았는지 가린다. 2_crop_blobs.py가 edge에 저장하는 값이다.

실행: python t04_edge_touch.py
"""

cols, rows = 120, 100  # 사진 크기 (너비, 높이)
boxes = {  # 이름: (x, y, w, h)
    "가운데": (50, 40, 30, 20),
    "왼쪽 끝": (0, 40, 30, 20),
    "아래 끝": (50, 80, 30, 20),
    "오른쪽에서 1칸 안": (89, 40, 30, 20),
}

for name, (x, y, w, h) in boxes.items():
    # TODO(빈칸): 왼쪽(x)·위(y)가 0인 경우는 적혀 있다. 오른쪽(x + w)이 cols, 아래(y + h)가 rows와 같은 경우를 or로 잇는다.
    edge = x == 0 or y == 0 or (x+w)==cols or (y+h)==rows
    print(f"{name}: {edge}")
