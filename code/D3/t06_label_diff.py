"""D3 t06 — 조원과 내가 같은 contour에 붙인 라벨을 견주어 일치율 po를 구한다. 5_compare_labels.py가 하는 계산이다.

실행: python t06_label_diff.py
"""

# contour 10개에 붙인 라벨 (번호는 클래스, x는 제외)
mine = ["1", "2", "3", "1", "x",
        "3", "2", "2", "3", "1"]
mate = ["1", "2", "1", "1", "x",
        "3", "2", "x", "3", "1"]

differ = []  # 라벨이 다른 contour의 번호
for i in range(len(mine)):
    if mine[i] != mate[i]:
        differ.append(i)
print(f"다른 덩어리: {differ}")
# TODO(빈칸): 일치율 po = 같게 붙인 수 ÷ 전체. 다른 덩어리 수는 len(differ), 전체는 len(mine)이다.
po = 1.0-len(differ)/len(mine)
print(f"일치율 po: {po:.2f}")
