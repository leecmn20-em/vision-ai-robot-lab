"""D4 실습 — 사진 한 장을 검출할 때 단계마다 시간이 얼마나 드는지 잰다. 다시 학습하지 않는다.

단계: 크기 맞추기(transform) → 백본과 FPN(특징 맵) → RPN(후보 상자) → 상자·클래스·마스크 단계(roi_heads) → 원래 크기로 되돌리기(postprocess).
설명 3 「Mask R-CNN이 답을 내는 순서」와 같은 순서로 model() 안을 한 단계씩 부른다.
실행: python 5d_stage_time.py   (code/D4 폴더에서. 검증용 사진을 돌려 가며 REPEAT번)
연습: 명령 끝에 sample. CPU면 몇 분 걸린다
화면과 결과 stage_time.txt: 단계마다 평균 ms와 비율, 단계 합, 같은 사진을 model()에 한 번에 넣은 평균 ms
읽는 법: 가장 오래 걸리는 단계가 검출 시간의 대부분을 차지한다. 실습 5의 detect_time.txt(사진 한 장 검출 시간)와 비교한다.
"""

import itertools
import time

import torch

from detector import device, load_model, to_tensor
from photo_dataset import WORK_DIR, load_photo, load_split

OUT_PATH = WORK_DIR / "stage_time.txt"
REPEAT = 20  # 잴 횟수 (앞의 WARMUP번은 빼고 잰다)
WARMUP = 3
STAGES = ["크기 맞추기", "백본과 FPN", "RPN (후보 상자)", "상자·클래스·마스크 단계", "원래 크기로 되돌리기"]


def stamp(dev) -> float:
    if dev.type == "cuda":
        torch.cuda.synchronize()  # GPU 계산이 끝날 때까지 기다려야 시간이 맞다
    return time.perf_counter()


@torch.no_grad()
def one_pass(model, img: torch.Tensor, dev) -> list[float]:
    t = [stamp(dev)]
    images, _ = model.transform([img])
    t.append(stamp(dev))
    feats = model.backbone(images.tensors)
    t.append(stamp(dev))
    proposals, _ = model.rpn(images, feats)
    t.append(stamp(dev))
    found, _ = model.roi_heads(feats, proposals, images.image_sizes)
    t.append(stamp(dev))
    model.transform.postprocess(found, images.image_sizes, [tuple(img.shape[-2:])])
    t.append(stamp(dev))
    return [1000 * (b - a) for a, b in itertools.pairwise(t)]


@torch.no_grad()
def main() -> None:
    dev = device()
    model, _ = load_model(dev)
    shots = load_split()["val"]
    imgs = [to_tensor(load_photo(s)[0], dev) for s in shots[:REPEAT]]
    staged, whole = [], []
    for k in range(WARMUP + REPEAT):
        img = imgs[k % len(imgs)]
        parts = one_pass(model, img, dev)
        t0 = stamp(dev)
        model([img])
        t1 = stamp(dev)
        if k >= WARMUP:
            staged.append(parts)
            whole.append(1000 * (t1 - t0))
    mean = torch.tensor(staged).mean(dim=0).tolist()
    total = sum(mean)
    lines = [f"{'GPU' if dev.type == 'cuda' else 'CPU'}, 사진 {REPEAT}번 평균 (앞 {WARMUP}번 뺌)", "단계                          ms     비율"]
    lines += [f"{name:<24} {ms:8.1f}   {ms / total:5.0%}" for name, ms in zip(STAGES, mean)]
    lines += [f"{'단계 합':<24} {total:8.1f}", f"{'model()에 한 번에':<24} {sum(whole) / len(whole):8.1f}"]
    text = "\n".join(lines)
    print(text)
    OUT_PATH.write_text(text + "\n", encoding="utf-8")
    print(f"저장: {OUT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
