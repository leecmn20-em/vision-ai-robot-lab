"""D4 t10 — 문턱마다 정검출·오분류·미검출·오검출 네 수에서 정밀도와 재현율을 낸다. 3_evaluate.py 출력 표 읽기와 같은 계산.

실행: python t10_precision_recall.py
"""

# SCORE_MIN별 (정검출, 오분류, 미검출, 오검출). 정답 물체는 모두 9개다.
sweep = {0.3: (8, 1, 0, 4), 0.5: (7, 1, 1, 1), 0.9: (4, 0, 5, 0), 0.99: (0, 0, 9, 0)}
for score_min, (correct, confused, missed, extra) in sweep.items():
    answers = correct + confused + missed  # 정답 물체 수
    n_pred = correct + confused + extra  # 모델이 낸 검출 수
    # TODO(빈칸): 정밀도 = 모델이 낸 검출 n_pred개 중 정검출의 비율. 검출이 하나도 없으면(n_pred가 0) None. 한 줄 조건식 `값 if 조건 else 다른 값`을 쓴다.
    precision = correct/n_pred
    recall = correct / answers  # 재현율 = 정답 물체 중 정검출의 비율
    shown = "—" if precision is None else f"{precision:.2f}"
    print(f"SCORE_MIN {score_min}: 정밀도 {shown}, 재현율 {recall:.2f}")

