"""D4 t01 — 남은 사진을 5장마다 1장 검증용으로 나눈다. photo_dataset.py의 split_leak()과 같은 줄. 옛 방식이라 검증용 사진의 앞뒤 사진이 학습용에 들어간다. 이 문제는 t11과 실습 2에서 본다.

실행: python t01_val_split.py
"""

VAL_EVERY = 5

for n_kept in (12, 4):
    kept = [f"s{n:03d}" for n in range(n_kept)]  # 뺀 사진을 제외하고 남은 사진
    train, val = [], []
    for i, shot in enumerate(kept):
        # TODO(빈칸): i가 4, 9, ... (5장째마다)이면 True
        is_val = i%5==4
        (val if is_val else train).append(shot)
    print(f"남은 {n_kept}장 -> val {val}, train {len(train)}장")
