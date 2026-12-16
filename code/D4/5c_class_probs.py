"""D4 실습 — 검증용 사진의 검출마다 클래스 확률 전체(softmax)를 보고, 모델이 어느 클래스와 헷갈렸는지 센다. 다시 학습하지 않는다.

실행: python 5c_class_probs.py   (code/D4 폴더에서. 검증용 사진 전체)
연습: 명령 끝에 sample
재는 방법: 모델이 낸 마지막 상자를 다시 넣어 클래스 단계(7×7로 잘라 다듬기 → box_head → box_predictor)를 한 번 더 돌리고 softmax를 한다.
      모델의 점수(score)는 다듬기 전 후보 상자에서 낸 값이라 이 확률과 조금 다르다. 차이의 평균을 화면에 낸다.
화면: 검출 수, 낸 클래스마다 확률 평균 표(행 = 모델이 낸 클래스, 열 = 클래스마다 확률 평균), 둘째로 높은 클래스 확률이 0.1 이상인 검출(헷갈린 짝)
결과: class_probs.csv (사진, 검출 번호, 낸 클래스, 점수, 다시 계산한 확률: 배경과 클래스마다, 둘째 클래스, 둘째 확률)
읽는 법: 점수 0.9인 검출도 남은 0.1이 어느 클래스에 갔는지 본다. 실습 3 실물 측정에서 적은 「헷갈릴 클래스 짝」과 같은 짝이 나오는지 비교한다.
"""

import csv
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from detector import SCORE_MIN, device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, load_split

OUT_PATH = WORK_DIR / "class_probs.csv"
SECOND_MIN = 0.1  # 둘째 클래스 확률이 이 값 이상이면 「헷갈린 검출」로 센다


@torch.no_grad()
def photo_probs(model, color: np.ndarray, dev) -> tuple[dict, torch.Tensor]:
    """(모델 출력에서 SCORE_MIN 이상만, 검출마다 클래스 확률(검출 수 × 클래스 수, 0번 = 배경))."""
    img = to_tensor(color, dev)
    out = model([img])[0]
    keep = out["scores"] >= SCORE_MIN
    out = {k: v[keep] for k, v in out.items()}
    images, _ = model.transform([img])
    feats = model.backbone(images.tensors)
    used = images.image_sizes[0]
    scale = torch.tensor([used[1] / color.shape[1], used[0] / color.shape[0]] * 2, device=dev)
    heads = model.roi_heads
    pooled = heads.box_roi_pool(feats, [out["boxes"] * scale], images.image_sizes)
    logits, _ = heads.box_predictor(heads.box_head(pooled))
    return out, F.softmax(logits, dim=-1)


def main() -> None:
    dev = device()
    model, classes = load_model(dev)
    ids = sorted(classes)
    names = {0: "배경", **classes}
    rows, mean_by_class, pairs, gaps = [], {c: [] for c in ids}, Counter(), []
    for shot in load_split()["val"]:
        out, probs = photo_probs(model, load_photo(shot)[0], dev)
        for i, (label, score, p) in enumerate(zip(out["labels"].tolist(), out["scores"].tolist(), probs.cpu().numpy())):
            other = p.copy()
            other[[0, label]] = -1  # 배경과 낸 클래스를 빼고 둘째 클래스를 찾는다
            second = int(other.argmax())
            rows.append([shot, i, label, round(score, 3), *[round(float(v), 3) for v in p], second, round(float(p[second]), 3)])
            mean_by_class[label].append(p)
            gaps.append(abs(score - float(p[label])))
            if p[second] >= SECOND_MIN:
                pairs[(label, second)] += 1
    with OUT_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["사진", "검출", "낸 클래스", "점수", *[f"p_{names[c]}" for c in [0, *ids]], "둘째 클래스", "둘째 확률"])
        w.writerows(rows)
    print(f"검증용 사진 {len(load_split()['val'])}장, SCORE_MIN {SCORE_MIN} 이상 검출 {len(rows)}개")
    print(f"점수와 다시 계산한 확률의 차이: 평균 {np.mean(gaps):.3f} (상자를 다듬은 뒤 다시 계산해서 생긴다)")
    print("낸 클래스마다 확률 평균 (행 = 모델이 낸 클래스, 열 = 확률)")
    print("낸 클래스       검출 " + "".join(f"{names[c][:8]:>10}" for c in [0, *ids]))
    for c in ids:
        if mean_by_class[c]:
            m = np.mean(mean_by_class[c], axis=0)
            print(f"{names[c]:<14} {len(mean_by_class[c]):>4} " + "".join(f"{v:>10.3f}" for v in m))
    print(f"둘째 클래스 확률이 {SECOND_MIN} 이상인 검출 (헷갈린 짝):")
    for (a, b), n in pairs.most_common():
        print(f"  낸 클래스 {names[a]}, 둘째 클래스 {names[b]}: {n}개")
    if not pairs:
        print("  없음 (모든 검출이 한 클래스에 거의 다 몰렸다)")
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
