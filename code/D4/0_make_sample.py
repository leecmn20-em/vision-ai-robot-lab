"""D4 — 카메라와 D3 라벨 없이 학습까지 연습할 사진과 라벨을 만든다. 실제 카메라 영상이 아니다. 실습실 카메라(Mech-Eye NANO-GL, 높이 355 mm)에서 잰 값을 따라 만들었다.

실행: cd code/D4 한 뒤 python 0_make_sample.py   (다른 폴더에서 실행하면 막는다)
결과: sample/d3/ 폴더에 D3가 만드는 것과 같은 모양으로
      floor_depth.tiff, color_000.png ~ color_021.png, depth_000.tiff ~ depth_021.tiff,
      labels/1_빨간상자 ~ 4_파란상자/, excluded/ (D3에서 x로 뺀 contour). blobs/는 비어 있다(모두 라벨링을 끝낸 상태)
연습: python 1_export_dataset.py sample → python 2_train_maskrcnn.py sample → python 3_evaluate.py sample (모두 sample 폴더 안에만 쓴다. 실제 dataset, model.pt는 건드리지 않는다)
- 연습이 끝나면 code/D4/sample 폴더만 지우면 된다.

실습실에서 잰 모습을 따라 한 것 (D2 0_make_sample.py와 같은 값):
- 바닥 depth는 작업대 한쪽 끝에서 다른 쪽 끝까지 342~374 mm로 달라진다. depth 노이즈는 한 장마다 σ 0.02 mm, 센서 고정 무늬(±0.25 mm)는 바닥과 장면에 똑같이 들어 있어 빼면 사라진다.
- 물체 오른쪽(+u)에는 depth가 빈 그림자 띠가 생기고, 폭은 물체 높이의 0.35배다. 가장자리는 번지지 않는다. 바닥에 작은 부스러기가 있다.

D4 연습에서 일부러 넣은 것:
- 물체 4종. 빨간 상자와 파란 상자는 모양과 크기가 같고 색만 다르다(높이 25 mm). 모델은 컬러 사진만 보므로 이 둘은 색으로만 구별한다.
- 사진 22장. 번호가 이어지는 4장은 한 자리에서 연달아 찍은 묶음이다. 묶음 안에서는 물체가 몇 mm만 움직이고 부스러기와 종이 조각은 같은 자리에 있다(그래서 이웃 사진이 서로 닮는다).
- 묶음마다 조명 밝기가 조금씩 다르다.
- 종이 조각(바닥에 붙은 색 종이, 높이 없음) 4장이 묶음마다 있다. 색을 바닥 회색과 섞은 정도가 제각각이라 모델이 높은 점수로 찾기도 낮은 점수로 찾기도 한다.
- 5번 사진은 빨간 상자와 판이 맞닿아 있고, 9번 사진은 파란 상자 하나가 화면 왼쪽 끝에 잘려 있다. 두 contour는 x로 빼서 excluded에 있고, 그래서 두 사진은 D4에서 통째로 빠진다.
"""

import importlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

SAVE_DIR = Path("sample/d3")
H, W = 1024, 1280  # Mech-Eye NANO-GL 영상 크기
FX = 1811.6  # px. NANO-GL 초점거리
Z0 = 355.0  # mm. 카메라에서 작업대까지 거리(홈 포즈)
PX_PER_MM = FX / Z0  # 약 5.1 px/mm
SIGMA_MM = 0.02  # depth 노이즈 표준편차 (mm)
PATTERN_MM = 0.25  # 센서 고정 무늬 (±mm)
FLOOR_NEAR_MM, FLOOR_FAR_MM = 342.0, 374.0
SHADOW_RATIO = 0.35  # 그림자 띠 폭 = 물체 높이 × 이 값
HOLE_COUNT = 3000  # 한 장에 흩어진 빈 픽셀 수
TABLE_GRAY = 170

SHOTS = 22
GROUP = 4  # 연달아 찍은 사진 수
PER_KIND = 2  # 사진 한 장에 종류마다 놓는 개수
DECOYS_PER_GROUP = 4
MOVE_MM, TURN_DEG = 3.0, 6.0  # 묶음 안에서 사진마다 물체가 움직이는 크기
GAP_MM = 19  # 같은 사진의 물체끼리 떨어뜨릴 가장 작은 간격. D3 find_objects의 GROUP_GAP_MM(15)보다 커야 따로 잡힌다
EDGE_MM = 30.0  # 물체 중심을 화면 가장자리에서 이만큼 떨어뜨린다

# 클래스 번호: (이름, 모양, (가로, 세로) mm, 높이 mm, 색 BGR)
KINDS = {
    1: ("빨간상자", "rect", (50, 28), 25.0, (40, 40, 200)),
    2: ("파란원통", "circle", (36, 36), 39.6, (200, 120, 40)),
    3: ("초록판", "rect", (58, 18), 15.5, (40, 160, 40)),
    4: ("파란상자", "rect", (50, 28), 25.0, (205, 85, 30)),
}
TOUCH_SHOT, EDGE_SHOT = 5, 9  # D3에서 x로 뺀 contour가 있는 사진


def floor_depth() -> np.ndarray:
    u = np.arange(W, dtype=np.float32)[None, :] / (W - 1)
    v = np.arange(H, dtype=np.float32)[:, None] / (H - 1)
    return FLOOR_NEAR_MM + (FLOOR_FAR_MM - FLOOR_NEAR_MM) * (0.69 * u + 0.31 * v)


def sensor_pattern() -> np.ndarray:
    smooth = cv2.GaussianBlur(np.random.default_rng(42).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 60)
    return (smooth / np.abs(smooth).max() * PATTERN_MM).astype(np.float32)


def radius_mm(kind: int) -> float:
    _, shape, (w, h), _, _ = KINDS[kind]
    return w / 2 if shape == "circle" else float(np.hypot(w, h) / 2)


def make_item(kind: int, center_mm: tuple[float, float], angle: float, shade: int) -> dict:
    return {"kind": kind, "c": center_mm, "ang": angle, "shade": shade}


def occupy(canvas: np.ndarray, it: dict, scale: float = 1.0) -> np.ndarray:
    """1 px = 1 mm 칸에 물체 모양을 그린다. 놓을 자리가 비었는지 볼 때 쓴다."""
    _, shape, (w, h), _, _ = KINDS[it["kind"]]
    c = (it["c"][0], it["c"][1])
    one = np.zeros(canvas.shape, np.uint8)
    if shape == "circle":
        cv2.circle(one, (round(c[0]), round(c[1])), round(w * scale / 2), 1, -1)
    else:
        cv2.fillPoly(one, [cv2.boxPoints((c, (w * scale, h * scale), it["ang"])).astype(np.int32)], 1)
    return one


def free_spot(rng: np.random.Generator, kind: int, canvas: np.ndarray, gap_mm: int, scale: float = 1.0) -> dict | None:
    """canvas에 이미 놓인 것에서 gap_mm 넘게 떨어진 자리를 골라 canvas에 칠하고 물체를 돌려준다. 못 찾으면 None."""
    keepout = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap_mm + 1, 2 * gap_mm + 1)))
    for _ in range(400):
        it = make_item(kind, (rng.uniform(EDGE_MM, W / PX_PER_MM - EDGE_MM), rng.uniform(EDGE_MM, H / PX_PER_MM - EDGE_MM)), float(rng.uniform(-90, 90)), int(rng.integers(-12, 13)))
        one = occupy(canvas, it, scale)
        if not (one & keepout).any():
            canvas |= one
            return it
    return None


def arrange(rng: np.random.Generator) -> tuple[list[dict], np.ndarray]:
    """한 묶음의 기본 배치: 종류마다 PER_KIND개를 서로 GAP_MM 넘게 떨어뜨려 놓는다. 중심은 mm, 영상 왼쪽 위가 (0, 0). 큰 물체부터 놓는다."""
    order = sorted((k for k in KINDS for _ in range(PER_KIND)), key=lambda k: -radius_mm(k))
    for _ in range(100):  # 자리가 안 나오면 처음부터 다시 놓는다
        canvas = np.zeros((round(H / PX_PER_MM) + 1, round(W / PX_PER_MM) + 1), np.uint8)
        items = [free_spot(rng, kind, canvas, GAP_MM) for kind in order]
        if all(items):
            return items, canvas
    raise RuntimeError("물체를 놓을 자리를 못 찾았습니다")


def decoys_for(canvas: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """묶음마다 같은 자리에 붙어 있는 종이 조각. 색은 닮은 물체 색을 바닥 회색과 섞은 것이다."""
    out: list[dict] = []
    for mix in (0.25, 0.4, 0.5, 0.6)[:DECOYS_PER_GROUP]:
        scale = float(rng.uniform(0.7, 1.0))
        it = free_spot(rng, int(rng.choice([1, 2, 3, 4])), canvas, 12, scale)
        if it is not None:
            out.append({**it, "mix": mix, "scale": scale, "shade": 0})
    return out


def debris_for(canvas: np.ndarray, rng: np.random.Generator, count: int = 8) -> list[tuple[float, float, int, float]]:
    """묶음마다 같은 자리의 부스러기 (u px, v px, 반지름 px, 높이 mm). 물체에서 25 mm 넘게 떨어진 곳에 놓는다."""
    keepout = cv2.dilate(canvas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51)))
    out = []
    while len(out) < count:
        u, v = rng.uniform(40, W - 40), rng.uniform(40, H - 40)
        if not keepout[round(v / PX_PER_MM), round(u / PX_PER_MM)]:
            out.append((u, v, int(rng.integers(3, 9)), float(rng.uniform(3, 8))))
    return out


def jitter(items: list[dict], rng: np.random.Generator) -> list[dict]:
    """같은 묶음의 다음 사진: 물체가 조금 움직이고 조금 돌아간다."""
    return [
        {**it, "c": (it["c"][0] + rng.uniform(-MOVE_MM, MOVE_MM), it["c"][1] + rng.uniform(-MOVE_MM, MOVE_MM)), "ang": it["ang"] + rng.uniform(-TURN_DEG, TURN_DEG)}
        for it in items
    ]


def footprint(it: dict, scale: float = 1.0) -> np.ndarray:
    """물체가 차지하는 칸 (uint8 0/255)."""
    _, shape, (w, h), _, _ = KINDS[it["kind"]]
    one = np.zeros((H, W), np.uint8)
    c = (it["c"][0] * PX_PER_MM, it["c"][1] * PX_PER_MM)
    if shape == "circle":
        cv2.circle(one, (round(c[0]), round(c[1])), round(w * scale * PX_PER_MM / 2), 255, -1)
    else:
        cv2.fillPoly(one, [cv2.boxPoints((c, (w * scale * PX_PER_MM, h * scale * PX_PER_MM), it["ang"])).astype(np.int32)], 255)
    return one


def render_depth(items: list[dict], debris: list, floor: np.ndarray, pattern: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height = np.zeros((H, W), np.float32)
    masks = []
    for it in items:
        one = footprint(it)
        height[one > 0] = KINDS[it["kind"]][3]
        masks.append(one)
    for u, v, r, top in debris:
        spot = np.zeros((H, W), np.uint8)
        cv2.circle(spot, (round(u), round(v)), r, 255, -1)
        height[spot > 0] = top
        masks.append(spot)
    band = np.zeros((H, W), bool)
    for it, one in zip(items + [{"kind": 0}] * len(debris), masks):
        top = KINDS[it["kind"]][3] if it["kind"] else float(height[one > 0].max())
        k = max(1, round(SHADOW_RATIO * top * PX_PER_MM))
        grown = cv2.dilate(one, np.ones((1, k + 1), np.uint8), anchor=(k, 0)) > 0  # 물체 오른쪽(+u)으로 k px
        band |= grown & (one == 0) & (height < top - 0.01)
    scene = (floor - height + pattern + rng.normal(0, SIGMA_MM, (H, W))).astype(np.float32)
    scene[band] = np.nan
    scene.flat[rng.integers(0, H * W, HOLE_COUNT)] = np.nan
    return scene


def render_color(items: list[dict], decoys: list[dict], gain: float, rng: np.random.Generator) -> np.ndarray:
    u = np.arange(W, dtype=np.float32)[None, :] / (W - 1)
    v = np.arange(H, dtype=np.float32)[:, None] / (H - 1)
    table = TABLE_GRAY + 14 * (0.5 - u) + 8 * (0.5 - v)  # 한쪽에서 오는 조명 때문에 한쪽이 더 밝다
    table = table + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3) * 6  # 작업대 결
    img = np.repeat(table[:, :, None], 3, axis=2).astype(np.float32)
    for d in decoys:
        one = footprint(d, d["scale"]) > 0
        base = np.array(KINDS[d["kind"]][4], np.float32)
        img[one] = base * (1 - d["mix"]) + TABLE_GRAY * d["mix"]
    shadow = np.zeros((H, W), np.float32)
    for it in items:
        shadow = np.maximum(shadow, np.roll(footprint(it), (7, 10), axis=(0, 1)).astype(np.float32) / 255)  # 조명 반대쪽으로 번지는 그림자
    img *= (1 - 0.22 * cv2.GaussianBlur(shadow, (0, 0), 5))[:, :, None]
    for it in items:
        one = footprint(it) > 0
        base = np.clip(np.array(KINDS[it["kind"]][4], np.float32) + it["shade"], 0, 255)
        inner = cv2.erode(one.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        img[one] = base * 0.72  # 가장자리는 윗면 둘레라 조금 어둡다
        img[inner] = base * (1 + 0.1 * (0.5 - u[0][None, :].repeat(H, 0)[inner]))[:, None]
    img = img * gain + rng.normal(0, 2.5, (H, W, 3))
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 0.8)


def save_blob(path: Path, shot: str, o: dict, floor: np.ndarray, depth: np.ndarray, color: np.ndarray, margin: int) -> None:
    """D3 2_crop_blobs.py가 저장하는 것과 같은 파일."""
    valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)
    height = np.where(valid, floor - depth, 0).astype(np.float32)
    x, y, w, h = cv2.boundingRect(o["contour"])
    x0, y0, x1, y1 = max(x - margin, 0), max(y - margin, 0), min(x + w + margin, W), min(y + h + margin, H)
    region = np.zeros(depth.shape, np.uint8)
    cv2.drawContours(region, [o["contour"]], -1, 255, cv2.FILLED)
    _, (rw, rh), _ = o["rect"]
    np.savez_compressed(
        path, color=color[y0:y1, x0:x1], height=height[y0:y1, x0:x1], mask=region[y0:y1, x0:x1], shot=int(shot[1:]),
        u=o["u"], v=o["v"], z=o["z"], height_mm=o["height"], angle=o["angle"], area=o["area"],
        long_side=max(rw, rh), short_side=min(rw, rh), edge=x == 0 or y == 0 or x + w == W or y + h == H,
    )


def special(items: list[dict], shot: int, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """x로 빼는 contour를 만드는 사진. (물체들, x로 뺄 물체들)."""
    if shot == TOUCH_SHOT:
        red = next(it for it in items if it["kind"] == 1)
        plate = next(it for it in items if it["kind"] == 3)
        plate["ang"], red["ang"] = 0.0, 0.0
        plate["c"] = (red["c"][0] + 25 + 29, red["c"][1])  # 빨간 상자 오른쪽 끝에 판 왼쪽 끝이 닿는다
        return items, [red, plate]
    if shot == EDGE_SHOT:
        box = next(it for it in items if it["kind"] == 4)
        box["c"], box["ang"] = (5.0, box["c"][1]), 0.0  # 왼쪽 20 mm 가까이가 화면 밖
        return items, [box]
    return items, []


def main() -> None:
    if not Path("1_export_dataset.py").exists():
        raise SystemExit("code/D4 폴더에서 실행하세요. 터미널에서 cd code/D4 한 뒤 python 0_make_sample.py를 다시 실행합니다.")
    sys.path.insert(0, str(Path("../D3").resolve()))
    find_objects = importlib.import_module("find_objects").find_objects  # D3 조 값(H_MIN, MIN_AREA) 그대로
    margin = importlib.import_module("2_crop_blobs").MARGIN
    if SAVE_DIR.exists():
        shutil.rmtree(SAVE_DIR)
    for sub in ("labels", "excluded", "blobs"):
        (SAVE_DIR / sub).mkdir(parents=True)
    for k, (name, *_rest) in KINDS.items():
        (SAVE_DIR / "labels" / f"{k}_{name}").mkdir()

    floor, pattern = floor_depth(), sensor_pattern()
    rng_floor = np.random.default_rng(0)
    floor_shot = (floor + pattern + rng_floor.normal(0, SIGMA_MM, (H, W))).astype(np.float32)
    floor_shot.flat[rng_floor.integers(0, H * W, HOLE_COUNT)] = np.nan
    cv2.imwrite(str(SAVE_DIR / "floor_depth.tiff"), floor_shot)

    summary = {"labels": {k: 0 for k in KINDS}, "excluded": 0}
    base: list[dict] = []
    for shot_no in range(SHOTS):
        group = shot_no // GROUP
        if shot_no % GROUP == 0:  # 새 자리: 새 배치, 새 종이 조각·부스러기, 새 조명
            rng_group = np.random.default_rng(100 + group)
            base, canvas = arrange(rng_group)
            decoys = decoys_for(canvas, rng_group)
            debris = debris_for(canvas, rng_group)
            gain = float(rng_group.uniform(0.92, 1.08))
        rng = np.random.default_rng(1000 + shot_no)
        for attempt in range(30):  # 움직임이 우연히 물체끼리 붙이면 다시 뽑는다
            items = jitter(base, rng) if shot_no % GROUP else [dict(it) for it in base]
            items, x_items = special(items, shot_no, rng)
            scene = render_depth(items, debris, floor_shot, pattern, rng)
            objects, _ = find_objects(floor_shot, scene)
            expected = len(items) - (1 if shot_no == TOUCH_SHOT else 0)
            if len(objects) == expected:
                break
        else:
            raise RuntimeError(f"s{shot_no:03d}: contour 수가 {len(objects)}개 (기대 {expected})")
        color = render_color(items, decoys, gain, rng)
        cv2.imwrite(str(SAVE_DIR / f"color_{shot_no:03d}.png"), color)
        cv2.imwrite(str(SAVE_DIR / f"depth_{shot_no:03d}.tiff"), scene)
        shot = f"s{shot_no:03d}"
        for k, o in enumerate(objects):
            inside = [it for it in items if cv2.pointPolygonTest(o["contour"], (it["c"][0] * PX_PER_MM, it["c"][1] * PX_PER_MM), False) >= 0]
            if len(inside) != 1 and not (shot_no == TOUCH_SHOT and len(inside) == 2):
                raise RuntimeError(f"{shot}: contour {k}에 물체 {len(inside)}개")
            left_out = any(it in x_items for it in inside)
            kind = inside[0]["kind"]
            target = SAVE_DIR / "excluded" if left_out else SAVE_DIR / "labels" / f"{kind}_{KINDS[kind][0]}"
            save_blob(target / f"{shot}_{k}.npz", shot, o, floor_shot, scene, color, margin)
            if left_out:
                summary["excluded"] += 1
            else:
                summary["labels"][kind] += 1
    (SAVE_DIR / "README.txt").write_text(
        "D4 연습용 사진과 라벨. python 0_make_sample.py가 만든다. 실제 D3 폴더가 아니다.\n"
        + json.dumps({KINDS[k][0]: n for k, n in summary["labels"].items()}, ensure_ascii=False) + f" 제외 {summary['excluded']}\n",
        encoding="utf-8",
    )
    print(f"연습용 사진 {SHOTS}장과 라벨 저장: {SAVE_DIR.resolve()}")
    print("클래스마다 라벨 contour:", {f"{k} {KINDS[k][0]}": n for k, n in summary["labels"].items()}, f"x로 뺀 contour {summary['excluded']}개 (사진 s{TOUCH_SHOT:03d}, s{EDGE_SHOT:03d})")
    print("다음: python 1_export_dataset.py sample")


if __name__ == "__main__":
    main()
