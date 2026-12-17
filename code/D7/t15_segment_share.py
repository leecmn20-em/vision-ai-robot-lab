"""D7 t15 — 경로 구간 2~6번 중 한 구간이 전체 시간의 몇 %를 쓰는지 구한다. 3b_segment_share.py가 구간마다 이 값을 낸다.

실행: python t15_segment_share.py
- 구간 시간 = 거리 ÷ 속도(t04). 몫(%) = 구간 시간 ÷ 합계 × 100.
- 가장 긴 구간 하나보다 위아래(2, 3, 5, 6번) 4구간의 합이 더 클 수 있다. 두 경우의 가장 긴 구간과 위아래 몫을 비교한다.
"""

SPEED_MM_S = 20.0  # 모든 구간 속도 (연습 기본값)
# 구간 2, 3, 4, 5, 6번의 거리(mm). 연습 경로 값이다(2_move_path.py 출력의 거리 ÷ 속도 식으로 나온 값)
CASES = {
    "놓을 곳이 멀 때 (4번 393.3 mm)": [157.7, 157.7, 393.3, 140.0, 140.0],
    "놓을 곳이 가까울 때 (4번 60.0 mm)": [157.7, 157.7, 60.0, 140.0, 140.0],
}

for label, distances in CASES.items():
    seconds = [d / SPEED_MM_S for d in distances]
    total = sum(seconds)
    shares = []
    for s in seconds:
        # TODO(빈칸): 이 구간 시간 s가 합계 total에서 차지하는 몫(%)을 쓴다. 예: 합계 40 s 중 10 s는 25.0
        share = ____
        shares.append(share)
    top = shares.index(max(shares))
    vertical = shares[0] + shares[1] + shares[3] + shares[4]  # 2, 3, 5, 6번
    print(f"{label}: 합계 {total:.1f} s, 가장 긴 구간 {top + 2}번 {seconds[top]:.1f} s ({shares[top]:.0f}%), 위아래 4구간 {vertical:.0f}%")
