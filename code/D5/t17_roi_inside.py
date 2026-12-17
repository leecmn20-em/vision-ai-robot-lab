"""D5 t17 — 점이 ROI 사각형 안인지 가린다. 1d_roi.py 빈칸과 같다.

실행: python t17_roi_inside.py
"""

roi = (150, 150, 1130, 874)  # (u0, v0, u1, v1) px. 1280 × 1024 사진 둘레 150 px를 뺀 사각형
points = [("가운데", 640, 512), ("왼쪽 위 모서리", 150, 150), ("오른쪽 끝", 1130, 500), ("오른쪽 가장자리 상자", 1185, 500), ("위", 640, 90)]


def inside_roi(u, v, roi):
    """왼쪽·위 경계는 안, 오른쪽·아래 경계는 밖으로 센다."""
    u0, v0, u1, v1 = roi
    # TODO(빈칸): u가 u0 이상 u1 미만이고, v가 v0 이상 v1 미만이면 True인 식을 쓴다.
    # 사용법: 파이썬은 a <= x < b처럼 비교를 이어 쓸 수 있다. 두 조건은 and로 묶는다.
    return ____


for name, u, v in points:
    print(f"{name} ({u}, {v}) →", "안" if inside_roi(u, v, roi) else "밖")
