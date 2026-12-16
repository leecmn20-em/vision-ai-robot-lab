"""D4 t09 — 점수가 문턱보다 낮은 검출을 버린다. detector.py의 detect()에서 SCORE_MIN으로 검출을 거르는 조건과 같다.

실행: python t09_score_min.py
"""

scores = [0.98, 0.91, 0.74, 0.50, 0.41, 0.33]  # 검출 점수 (높은 순)
labels = [1, 2, 1, 3, 2, 1]  # 검출의 클래스 번호
for score_min in (0.3, 0.5, 0.9):
    # TODO(빈칸): 점수가 score_min 이상인 (점수, 클래스) 쌍만 남긴 목록 (리스트 내포). 두 목록을 zip(scores, labels)로 짝지어 반복한다.
    kept = [pair for pair in zip(scores, labels) if pair[0]>=score_min]
    print(f"SCORE_MIN {score_min}: 검출 {len(kept)}개, 클래스 {[label for _, label in kept]}")

# 점수가 정확히 0.50인 검출(클래스 3)이 SCORE_MIN 0.5에서 남는지는 위 출력의 클래스 목록에서 확인한다.
print("끝")
