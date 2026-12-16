"""D4 실습 — 같은 model.pt에 조건이 달라진 검증용 사진을 넣고 네 수가 어떻게 달라지는지 본다. 다시 학습하지 않는다.

학습 사진은 모두 같은 조명, 같은 카메라 높이와 방향에서 찍었다. 로봇을 돌릴 때 그 조건이 달라지면 모델이 본 적 없는 사진이 들어온다.
검증용 사진을 아래처럼 바꿔서 그 상황을 흉내 낸다. 정답 마스크도 사진과 같이 옮기므로 채점 방식은 3_evaluate.py와 같다.
  same            그대로 (3_evaluate.py와 같은 값이 나와야 한다)
  dark, dark2     밝기 0.5배, 0.25배 (조명이 어두워졌다)
  bright, bright2 밝기 1.5배, 2.5배 (조명이 밝아졌다. 255를 넘는 값은 255로 잘려 색이 하얗게 날아간다)
  blur, blur2     15 px, 45 px 크기로 흐리게 (초점이 안 맞거나 흔들렸다)
  rot180          180° 돌림 (카메라나 작업대를 반대 방향으로 놓았다)
  small, small2   0.8배, 0.5배로 줄임 (카메라가 높아져 물체가 작게 찍혔다. 가장자리 빈 곳은 사진의 중간 색으로 채운다)
  gray            흑백으로 (색이 없어졌다. 모양이 같고 색만 다른 클래스가 있으면 여기서 틀린다)
실행: python 5b_shift_test.py   (code/D4 폴더에서. model.pt와 dataset이 있어야 한다)
      python 5b_shift_test.py dark=0.1   (값을 직접 준다. same과 그 조건만 돌린다. 쓸 수 있는 이름: dark, bright, blur, small. 여러 개를 줘도 된다)
연습: 명령 끝에 sample. GPU가 없으면 --cpu
화면: 조건마다 네 수와 정밀도·재현율, same과의 재현율 차이
결과: shift_test.txt(값을 직접 주면 shift_custom.txt), shift 폴더에 조건마다 결과 그림(shift/dark/s014.png ...)
"""

import importlib
import sys
from functools import partial

import cv2
import numpy as np

from detector import device, load_model
from photo_dataset import WORK_DIR, load_photo, load_split

eval_mod = importlib.import_module("3_evaluate")
compare_mod = importlib.import_module("6_compare")

OUT_DIR = WORK_DIR / "shift"
TXT_PATH = WORK_DIR / "shift_test.txt"
CUSTOM_PATH = WORK_DIR / "shift_custom.txt"  # 값을 직접 줬을 때


def scale_brightness(color: np.ndarray, k: float) -> np.ndarray:
    """밝기를 k배 한다. uint8은 255를 넘으면 0부터 다시 세므로 먼저 자른다(t16)."""
    return np.clip(color.astype(np.float32) * k, 0, 255).astype(np.uint8)


def shrink(color: np.ndarray, masks: np.ndarray, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """사진 가운데를 기준으로 ratio배로 줄인다. 마스크도 같이 줄인다."""
    rows, cols = color.shape[:2]
    m = cv2.getRotationMatrix2D((cols / 2, rows / 2), 0, ratio)
    fill = [int(v) for v in np.median(color.reshape(-1, 3), axis=0)]  # 사진의 중간 색 = 대부분 바닥 색
    small = cv2.warpAffine(color, m, (cols, rows), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    small_masks = [cv2.warpAffine(mask, m, (cols, rows), flags=cv2.INTER_NEAREST) for mask in masks]
    return small, np.array(small_masks, masks.dtype).reshape(masks.shape)


def blur(color: np.ndarray, size: float) -> np.ndarray:
    """size px 창으로 흐리게 한다. 창 크기는 홀수여야 해서 짝수면 1을 더한다."""
    k = max(int(size) | 1, 1)
    return cv2.GaussianBlur(color, (k, k), 0)


def to_gray(color: np.ndarray) -> np.ndarray:
    """흑백으로 바꾼 뒤 모델이 받는 3채널 모양으로 되돌린다."""
    return cv2.cvtColor(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def change(how: str, value: float, color: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """방법 how와 값 value로 (컬러, 정답 마스크들)을 바꾼다."""
    if how in ("dark", "bright"):
        return scale_brightness(color, value), masks
    if how == "blur":
        return blur(color, value), masks
    if how == "rot180":
        return np.ascontiguousarray(color[::-1, ::-1]), np.ascontiguousarray(masks[:, ::-1, ::-1])
    if how == "small":
        return shrink(color, masks, value)
    if how == "gray":
        return to_gray(color), masks
    return color, masks


def load_changed(how: str, value: float, shot: str):
    """검증용 사진 한 장을 읽어 바꾼 (컬러, 정답 마스크들, 클래스 번호들)."""
    color, masks, labels = load_photo(shot)
    return (*change(how, value, color, masks), labels)


WHAT = {"dark": "밝기 {}배", "bright": "밝기 {}배", "blur": "{} px로 흐리게", "small": "{}배로 줄임"}  # 값을 받는 방법
KINDS = [  # (조건 이름, 방법, 값)
    ("same", "same", 0),
    ("dark", "dark", 0.5),
    ("dark2", "dark", 0.25),
    ("bright", "bright", 1.5),
    ("bright2", "bright", 2.5),
    ("blur", "blur", 15),
    ("blur2", "blur", 45),
    ("rot180", "rot180", 0),
    ("small", "small", 0.8),
    ("small2", "small", 0.5),
    ("gray", "gray", 0),
]


def custom_kinds(args: list[str]) -> list[tuple[str, str, float]]:
    """`dark=0.1` 같은 인자를 (조건 이름, 방법, 값)으로 읽는다. 조건 이름은 인자 그대로다."""
    kinds = []
    for a in args:
        how, _, value = a.partition("=")
        if how not in WHAT:
            raise SystemExit(f"모르는 조건 {a}. 값을 줄 수 있는 이름: {', '.join(WHAT)}  예: dark=0.1")
        try:
            number = float(value)
        except ValueError:
            raise SystemExit(f"{a}: = 뒤에 숫자를 적습니다. 예: {how}=0.5") from None
        if number <= 0 or (how == "small" and number > 1):
            raise SystemExit(f"{a}: 값은 0보다 커야 합니다(small은 1 이하).")
        kinds.append((a, how, number))
    return kinds


def describe(how: str, value: float) -> str:
    return WHAT[how].format(f"{value:g}") if how in WHAT else {"same": "그대로", "rot180": "180° 돌림", "gray": "흑백"}[how]


def main() -> None:
    custom = custom_kinds([a for a in sys.argv[1:] if "=" in a])
    kinds = [KINDS[0], *custom] if custom else KINDS
    dev = device()
    model, classes = load_model(dev)
    shots = load_split()["val"]
    lines = ["조건\t바꾼 것\t정검출\t오분류\t미검출\t오검출\t정밀도\t재현율\tsame 대비 재현율"]
    base_recall = None
    for name, how, value in kinds:
        folder = OUT_DIR / name.replace("=", "_")
        result = eval_mod.evaluate(model, classes, shots, dev, folder, partial(load_changed, how, value))
        precision, recall = compare_mod.rates(result)
        if name == "same":
            base_recall = recall
        diff = "" if name == "same" or recall is None or base_recall is None else f"{recall - base_recall:+.2f}"
        lines.append(
            f"{name}\t{describe(how, value)}\t{result['correct']}\t{result['confused']}\t{result['missed']}\t{result['false']}"
            f"\t{compare_mod.show(precision)}\t{compare_mod.show(recall)}\t{diff}"
        )
    text = "\n".join(lines)
    print(text)
    path = CUSTOM_PATH if custom else TXT_PATH
    path.write_text(text + "\n", encoding="utf-8")
    print(f"저장: {path.as_posix()}, 그림 {OUT_DIR.as_posix()}/조건 이름/ 폴더")


if __name__ == "__main__":
    main()
