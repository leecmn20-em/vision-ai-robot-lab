"""D4 t07 — 짝이 되지 못한 정답은 미검출, 짝이 없는 검출은 오검출이다. 3_evaluate.py의 main()과 같은 줄.

실행: python t07_missed.py
"""

true_labels = [1, 1, 2, 3]  # 정답 물체 4개의 클래스
n_pred = 4  # 모델이 낸 검출 4개
pairs = {0: (0, 0.9), 1: (3, 0.7)}  # {검출 번호: (정답 번호, IoU)}

# TODO(빈칸): 짝이 된 적 없는 정답 번호들. 정답 번호는 range(len(true_labels)), 짝이 된 정답 번호는 pairs 값 (정답 번호, IoU)의 앞 칸이다.
missed = [p for p in range(len(true_labels)) if p not in (pair[0] for pair in pairs.values())]
extra = [p for p in range(n_pred) if p not in pairs]  # 짝 없는 검출 = 오검출
print("미검출 정답 번호:", sorted(missed))
print("미검출 클래스:", [true_labels[t] for t in sorted(missed)])
print("오검출 검출 번호:", extra)
