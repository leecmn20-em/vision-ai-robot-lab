"""D4 t20 — 3×3 필터로 5×5 사진을 합성곱한다. 설명 3의 합성곱 쪽과 같은 계산이고, 2f_first_filters.py가 7×7·색 3장으로 하는 일이다.

실행: python t20_conv3x3.py
"""

# 왼쪽 두 줄은 어둡고(0) 오른쪽 세 줄은 밝은(9) 사진
image = [[0, 0, 9, 9, 9] for _ in range(5)]
# 세로 가장자리 필터: 오른쪽이 밝고 왼쪽이 어두우면 큰 값을 낸다
kernel = [[-1, 0, 1],
          [-1, 0, 1],
          [-1, 0, 1]]
out = []
for r in range(3):  # 여백 없이 필터가 사진 안에 다 들어가는 자리만: 5 - 3 + 1 = 3
    row = []
    for c in range(3):
        # TODO(빈칸): 필터 9칸과 그 자리 사진 9칸을 칸끼리 곱해 모두 더한다.
        # 사용법: 사진에서 필터의 (i, j) 칸과 겹치는 칸은 image[r + i][c + j]다. sum(... for i in range(3) for j in range(3))
        row.append(____)
    out.append(row)
for row in out:
    print(row)
print("가장자리(0에서 9로 바뀌는 곳)에서 가장 큰 값:", max(max(row) for row in out))
