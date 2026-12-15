"""D3 t10 — 클래스마다 개수가 한쪽으로 치우쳤는지 숫자 하나로 본다. 6_data_stats.py의 치우침 줄이 하는 계산이다.

실행: python t10_imbalance.py
"""

counts = {"1_상자": 42, "2_원통": 38, "3_판": 14}  # 클래스마다 라벨링한 contour 수
target = 30  # 클래스마다 모을 개수

# TODO(빈칸): 치우침 = 가장 많은 클래스의 개수 ÷ 가장 적은 클래스의 개수. max(), min()에 counts.values()를 넣는다.
imbalance = max(counts.values())/min(counts.values())
print(f"치우침: {imbalance:.1f}")
for name, c in counts.items():
    print(f"{name}: {c}개" + (f", {target - c}개 모자람" if c < target else ""))
print("치우침이 3.0이고 3_판이 16개 모자람으로 나오면 맞다")
