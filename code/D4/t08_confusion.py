"""D4 t08 — 혼동 표에 세어 넣고 정검출·오분류를 읽는다. 3_evaluate.py의 table과 correct 계산과 같은 줄.

실행: python t08_confusion.py
"""

import numpy as np

table = np.zeros((4, 4), int)  # [정답, 모델]. 0번 행 = 오검출, 0번 열 = 미검출
rows = [1, 2, 3]  # 클래스 번호
# (정답 클래스, 모델이 낸 클래스). 0 = 짝이 없음
results = [(1, 1), (1, 1), (2, 2), (2, 3), (3, 3), (3, 0), (0, 2)]
for true, pred in results:
    table[true, pred] += 1

# TODO(빈칸): 정검출 = 정답과 모델의 클래스가 같은 칸(대각선)의 합
# 사용법: np.trace(표)는 정사각 배열의 대각선(0행 0열, 1행 1열, ...) 합을 낸다. 예: np.trace(np.eye(3))은 3.0. 이 표는 table[0, 0]이 항상 0이라 0번 칸까지 더해도 같다. 클래스 번호 반복으로 직접 더해도 된다.
correct = np.trace(table)
confused = sum(table[t, p] for t in rows for p in rows if t != p)
print(table)
print(f"정검출 {correct}, 오분류 {confused}, 미검출 {table[1:, 0].sum()}, 오검출 {table[0, 1:].sum()}")
