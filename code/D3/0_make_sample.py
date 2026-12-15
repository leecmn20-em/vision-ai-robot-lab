"""D3 — 카메라 차례를 기다리는 동안 쓸 연습용 사진을 만든다. 실제 카메라 영상이 아니다. 실습실 카메라(Mech-Eye NANO-GL, 높이 355 mm)에서 잰 값을 따라 만들었다.

물체 3종(상자, 원통, 판)을 사진마다 다른 자리·각도로 놓은 사진 8장을 만든다.
- 6번 사진: 상자와 판이 맞붙어 있다 (contour 하나로 잡힌다. 물체 6개가 contour 5개가 된다)
- 7번 사진: 상자 하나가 화면 왼쪽 가장자리에 잘려 있다. 키 큰 원통 오른쪽 가까이에 놓은 상자는 원통 그림자에 왼쪽이 가려져 일부만 잡힌다. 오른쪽 아래에는 물체가 아닌 손도 있다 (물체 6개가 contour 7개가 된다)
- 사진마다 상자·원통 색을 흐리게 칠한 종이 조각 5장이 바닥에 붙어 있다. 높이가 없어 depth로는 contour가 안 되지만 컬러로는 물체처럼 보인다
  (D4 연습에서 모델이 이 종이를 낮은 점수로 찾아, SCORE_MIN을 바꾸면 잘못 찾는 수가 달라진다)
실행: python 0_make_sample.py
결과: captures/sample/floor_depth.tiff, captures/sample/color_000.png ~ color_007.png, captures/sample/depth_000.tiff ~ depth_007.tiff
연습: python 2_crop_blobs.py sample → python 3_label_blobs.py sample → python 4_review_labels.py sample (연습 contour, 라벨, 점검 그림도 captures/sample 폴더 안에 만든다)
D4 연습은 D4의 0_make_sample.py가 만드는 자체 연습 데이터를 쓴다: code/D4에서 python 0_make_sample.py → python 1_export_dataset.py sample → python 2_train_maskrcnn.py sample → python 3_evaluate.py sample (이 라벨을 읽고 결과는 code/D4/sample 폴더에 만든다)
- 연습 사진은 captures/sample 폴더에만 만든다. 1_capture_shots.py로 실제로 찍은 captures의 사진과 blobs, labels, excluded, review 폴더는 건드리지 않는다. 실제로 찍은 뒤에 실행해도 된다.
- 강사는 captures 폴더의 사진과 code/D3의 blobs, labels, excluded, review를 보고 확인하므로 captures/sample은 확인 대상이 아니다.
- 실습실에서 잰 모습을 따라 한 것: 바닥 depth는 작업대 한쪽 끝에서 다른 쪽 끝까지 342~374 mm로 달라진다. depth 노이즈는 한 장마다 σ 0.02 mm이고,
  센서가 가진 고정 무늬(±0.25 mm)는 바닥 사진과 장면 사진에 똑같이 들어 있어 빼면 사라진다. 물체 오른쪽(+u)에는 depth가 빈 그림자 띠가 생기고, 폭은 물체 높이의 0.35배다.
  물체 가장자리는 번지지 않고, 높이가 4~9 mm인 작은 부스러기가 곳곳에 있다.
- 물체 사이 가장자리 간격은 22 mm 넘게 띄운다(find_objects.py가 15 mm보다 가까운 조각을 한 물체로 묶는다). 판 두께는 개체마다 10.8~13.0 mm로 달라서, 가장 얇은 판이 H_MIN의 위쪽 끝을 정한다.
"""

from pathlib import Path

import cv2
import numpy as np

SAVE_DIR = Path("captures/sample")
H, W = 1024, 1280  # Mech-Eye NANO-GL 영상 크기
FX = 1811.6  # px. NANO-GL 초점거리
Z0 = 355.0  # mm. 카메라에서 작업대까지 거리(홈 포즈)
PX_PER_MM = FX / Z0  # 약 5.1 px/mm
SIGMA_MM = 0.02  # depth 픽셀마다 더하는 노이즈의 표준편차(mm). 바닥 사진과 장면 사진에 따로 더한다
PATTERN_MM = 0.25  # 센서 고정 무늬의 크기(±mm). 바닥 사진과 장면 사진에 똑같이 더해져서 높이에서는 사라진다
FLOOR_NEAR_MM, FLOOR_FAR_MM = 342.0, 374.0  # 바닥 depth가 왼쪽 위에서 오른쪽 아래로 갈수록 커진다
SHADOW_RATIO = 0.35  # 물체 오른쪽(+u)의 빈 픽셀 띠 폭 = 물체 높이 × 이 값
HOLE_COUNT = 3000  # 한 장에 흩어진 빈 픽셀 수
SHOTS = 8
PER_KIND = 2  # 사진 한 장에 종류마다 놓는 개수
GAP_MM_TRY = (40.0, 30.0, 22.0)  # mm. 물체 가장자리 사이 간격. 앞에서부터 시도하고 자리가 안 나오면 다음으로 좁힌다
EDGE_PX = 110  # px. 무작위로 놓는 물체는 화면 가장자리에서 이만큼 떨어뜨린다
SIDE_MARGIN = 24  # 부스러기가 영상 가장자리에서 떨어질 거리 px
DEBRIS_COUNT = 10  # 부스러기 개수(30~400 px). 그림자 띠 바로 옆에 흩어진다
SPECK_COUNT = 30  # 가장자리 근처의 1~2 픽셀짜리 튄 점. opening(작은 점 지우기)이 지운다

# 이름: (모양, (가로, 세로) px, 높이 mm, 높이 편차 (아래, 위) mm, 색 BGR)
KINDS = {
    "상자": ("rect", (200, 130), 30.0, (-0.2, 0.2), (40, 40, 190)),
    "원통": ("circle", (150, 150), 50.0, (-0.2, 0.2), (190, 120, 40)),
    "판": ("rect", (260, 80), 12.0, (-1.2, 1.0), (60, 160, 60)),
}
DECOYS = [("상자", 0.3), ("원통", 0.3), ("상자", 0.35), ("상자", 0.4), ("상자", 0.45)]  # 종이 조각: (닮은 물체, 색을 바닥 회색 170으로 섞는 비율)
DECOY_GAP = 200  # px. 종이 조각 중심을 물체·다른 조각 중심과 이만큼 떨어뜨린다
HAND_COLOR = (120, 150, 215)  # 물체가 아닌 손: 살구색 BGR
HAND_MM = 24.0  # 손 윗면 높이
# 일부러 넣는 경우: 사진 번호: [(이름, 중심, 각도)]
FIXED = {
    6: [("상자", (300, 300), 0), ("판", (530, 300), 0)],  # 상자 오른쪽 끝(x=400)에 판 왼쪽 끝이 닿는다
    # 상자 하나는 왼쪽 60 px가 화면 밖이다. 원통(높이 50 mm) 그림자 띠가 오른쪽 89 px라, 10 px 띄워 놓은 상자는 왼쪽 79 px가 가려지고 오른쪽 121 px만 contour로 잡힌다
    7: [("상자", (40, 500), 0), ("원통", (560, 700), 0), ("상자", (745, 700), 0)],
}
HAND_AT = {7: (1120, 790)}  # 사진 번호: 손 중심


def item(kind: str | None, center, angle: float, top: float, color, **extra) -> dict:
    return {"kind": kind, "c": center, "ang": angle, "top": top, "color": color, **extra}


def floor_depth() -> np.ndarray:
    """기울어진 바닥 depth. 왼쪽 위 342 mm, 오른쪽 아래 374 mm."""
    u = np.arange(W, dtype=np.float32)[None, :] / (W - 1)
    v = np.arange(H, dtype=np.float32)[:, None] / (H - 1)
    return FLOOR_NEAR_MM + (FLOOR_FAR_MM - FLOOR_NEAR_MM) * (0.69 * u + 0.31 * v)


def sensor_pattern() -> np.ndarray:
    """바닥 사진과 장면 사진에 똑같이 더해지는 고정 무늬(mm). 가장 큰 값이 ±PATTERN_MM."""
    smooth = cv2.GaussianBlur(np.random.default_rng(42).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 60)
    return (smooth / np.abs(smooth).max() * PATTERN_MM).astype(np.float32)


def shape_mask(it: dict) -> np.ndarray:
    """물체 하나가 차지하는 칸(255)."""
    one = np.zeros((H, W), np.uint8)
    if it["kind"] == "손":
        cx, cy = it["c"]
        cv2.ellipse(one, (round(cx), round(cy)), (95, 110), 20, 0, 360, 255, -1)  # 손바닥
        for dx, dy, ang in ((-70, -140, -25), (-25, -165, -8), (25, -165, 8), (75, -135, 25)):  # 손가락
            cv2.ellipse(one, (round(cx + dx), round(cy + dy)), (24, 70), ang, 0, 360, 255, -1)
        return one
    shape, size, *_ = KINDS[it["kind"]]
    if shape == "circle":
        cv2.circle(one, (round(it["c"][0]), round(it["c"][1])), size[0] // 2, 255, -1)
    else:
        cv2.fillPoly(one, [cv2.boxPoints((it["c"], size, it["ang"])).astype(np.int32)], 255)
    return one


def paint(items: list[dict]) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """높이(mm), 색, 물체마다의 칸을 만든다. 나중에 쓴 물체가 위에 그려진다."""
    height = np.zeros((H, W), np.float32)
    color = np.full((H, W, 3), 170, np.uint8)
    masks = []
    for it in items:
        one = shape_mask(it)
        height[one > 0] = it["top"]
        color[one > 0] = it["color"]
        masks.append(one)
    return height, color, masks


def shadow_band(items: list[dict], height: np.ndarray, masks: list[np.ndarray]) -> np.ndarray:
    """카메라와 투사기가 어긋나 생기는 빈 픽셀. 물체 오른쪽(+u) 가장자리에서 폭 = 높이 × SHADOW_RATIO. 더 높은 곳에는 생기지 않는다."""
    band = np.zeros((H, W), bool)
    for it, one in zip(items, masks):
        k = max(1, round(SHADOW_RATIO * it["top"] * PX_PER_MM))
        grown = cv2.dilate(one, np.ones((1, k + 1), np.uint8), anchor=(k, 0)) > 0
        band |= grown & (one == 0) & (height < it["top"] - 0.01)
    return band


def keepout(items: list[dict]) -> np.ndarray:
    """부스러기를 놓으면 안 되는 곳: 물체와 그림자 띠 둘레, 영상 가장자리."""
    height, _, masks = paint(items)
    area = (height > 0) | shadow_band(items, height, masks)
    area = cv2.dilate(area.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    area[:SIDE_MARGIN] = area[-SIDE_MARGIN:] = True
    area[:, :SIDE_MARGIN] = area[:, -SIDE_MARGIN:] = True
    return area


def scatter_debris(items: list[dict], rng: np.random.Generator, count: int) -> list[dict]:
    """물체 오른쪽 그림자 띠 바로 바깥에 부스러기(30~400 px, 높이 4~9 mm)를 흩뿌린다. 일부는 다른 쪽에도 놓는다."""
    blocked = keepout(items)
    taken = np.zeros((H, W), bool)
    out: list[dict] = []
    tries = 0
    while len(out) < count and tries < 4000:
        tries += 1
        base = items[int(rng.integers(len(items)))]
        reach = 100 + SHADOW_RATIO * base["top"] * PX_PER_MM + 40
        near_shadow = len(out) % 3 != 2
        u = base["c"][0] + (rng.uniform(reach - 10, reach + 90) if near_shadow else rng.uniform(-reach - 120, reach + 120))
        v = base["c"][1] + rng.uniform(-110, 110)
        area = rng.uniform(30, 400)
        ratio = rng.uniform(0.5, 1.0)
        a = (area / (np.pi * ratio)) ** 0.5  # 긴 반지름
        if not (0 <= int(v) < H and 0 <= int(u) < W) or blocked[int(v), int(u)] or taken[int(v), int(u)]:
            continue
        spot = np.zeros((H, W), np.uint8)
        cv2.ellipse(spot, (int(u), int(v)), (max(round(a), 2), max(round(a * ratio), 2)), float(rng.uniform(0, 180)), 0, 360, 255, -1)
        if (spot > 0).sum() < 30 or (blocked & (spot > 0)).any():
            continue
        taken |= cv2.dilate(spot, np.ones((41, 41), np.uint8)) > 0
        out.append({"spot": spot, "top": float(rng.uniform(4, 9)), "color": (int(rng.integers(40, 110)),) * 3})
    return out


def render(items: list[dict], seed: int, floor: np.ndarray, pattern: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """장면 depth와 색을 만든다. items = 물체(그림자 띠가 생긴다). 부스러기와 튄 점은 따로 흩뿌린다."""
    rng = np.random.default_rng(seed)
    height, color, masks = paint(items)
    band = shadow_band(items, height, masks)
    for e in scatter_debris(items, rng, DEBRIS_COUNT):
        spot = e["spot"]
        height[spot > 0] = e["top"]
        color[spot > 0] = e["color"]
        k = max(1, round(SHADOW_RATIO * e["top"] * PX_PER_MM))
        band |= (cv2.dilate(spot, np.ones((1, k + 1), np.uint8), anchor=(k, 0)) > 0) & (spot == 0) & (height < e["top"] - 0.01)
    edge = (cv2.dilate((height > 0).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0) & (height == 0) & ~band
    edge[:SIDE_MARGIN] = edge[-SIDE_MARGIN:] = False
    edge[:, :SIDE_MARGIN] = edge[:, -SIDE_MARGIN:] = False
    vs, us = np.nonzero(edge)
    for i in rng.choice(vs.size, SPECK_COUNT, replace=False):  # 물체 가장자리 근처 1~2 픽셀 튄 점
        size = int(rng.integers(1, 3))
        height[vs[i]:vs[i] + size, us[i]:us[i] + size] = rng.uniform(6, 12)
    scene = (floor - height + pattern + rng.normal(0, SIGMA_MM, (H, W))).astype(np.float32)
    scene[band] = np.nan
    scene.flat[rng.integers(0, H * W, HOLE_COUNT)] = np.nan
    return scene, color


def place(rng: np.random.Generator, occupied: np.ndarray, make) -> tuple[float, float, float]:
    """이미 놓은 것과 가장자리 간격이 GAP_MM_TRY 넘게 떨어진 자리를 고른다. 자리가 안 나오면 간격을 좁힌다. (중심 u, 중심 v, 각도)."""
    free = cv2.distanceTransform((occupied == 0).astype(np.uint8), cv2.DIST_L2, 5)  # 칸마다 가장 가까운 물체까지 거리(px)
    for gap_mm in GAP_MM_TRY:
        for _ in range(400):
            c = (float(rng.uniform(EDGE_PX, W - EDGE_PX)), float(rng.uniform(EDGE_PX, H - EDGE_PX)))
            angle = float(rng.uniform(-90, 90))
            one = make(c, angle)
            ys, xs = np.nonzero(one)
            if xs.min() < EDGE_PX // 2 or xs.max() >= W - EDGE_PX // 2 or ys.min() < EDGE_PX // 2 or ys.max() >= H - EDGE_PX // 2:
                continue
            if free[ys, xs].min() > gap_mm * PX_PER_MM:
                return c[0], c[1], angle
    raise SystemExit("물체를 놓을 자리를 찾지 못했습니다. GAP_MM_TRY를 줄이세요.")


def add_decoys(rng: np.random.Generator, color: np.ndarray, taken: list[tuple[float, float]]) -> None:
    """높이 없는 종이 조각을 컬러에만 칠한다. 자리를 못 찾으면 그 조각은 건너뛴다."""
    for name, mix in DECOYS:
        shape, size, _, _, bgr = KINDS[name]
        bgr = tuple(int(c * (1 - mix) + 170 * mix) for c in bgr)
        for _ in range(500):
            center = (float(rng.uniform(120, W - 120)), float(rng.uniform(120, H - 120)))
            if all(np.hypot(center[0] - t[0], center[1] - t[1]) > DECOY_GAP for t in taken):
                break
        else:
            continue
        taken.append(center)
        scale = float(rng.uniform(0.6, 1.0))
        if shape == "circle":
            cv2.circle(color, (round(center[0]), round(center[1])), int(size[0] * scale) // 2, bgr, -1)
        else:
            corners = cv2.boxPoints((center, (size[0] * scale, size[1] * scale), float(rng.uniform(-90, 90)))).astype(np.int32)
            cv2.fillPoly(color, [corners], bgr)


def make_item(rng: np.random.Generator, name: str, center, angle: float) -> dict:
    """물체 하나. 높이는 종류마다 정한 값에 개체 편차를 더하고, 색은 ±15 밝기가 다르다."""
    _, _, top, (lo, hi), bgr = KINDS[name]
    shade = int(rng.integers(-15, 16))
    return item(name, center, angle, round(top + float(rng.uniform(lo, hi)), 2), tuple(int(np.clip(c + shade, 0, 255)) for c in bgr))


def main() -> None:
    rng = np.random.default_rng(0)
    rng_decoy = np.random.default_rng(1)  # 종이 조각은 따로 뽑아 물체 자리는 종이가 없을 때와 같게 둔다
    floor = floor_depth()
    pattern = sensor_pattern()

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    floor_rng = np.random.default_rng(7)
    floor_shot = (floor + pattern + floor_rng.normal(0, SIGMA_MM, (H, W))).astype(np.float32)
    floor_shot.flat[floor_rng.integers(0, H * W, HOLE_COUNT)] = np.nan
    cv2.imwrite(str(SAVE_DIR / "floor_depth.tiff"), floor_shot)

    for i in range(SHOTS):
        items = [make_item(rng, n, c, a) for n, c, a in FIXED.get(i, [])]
        if i in HAND_AT:
            items.append(item("손", HAND_AT[i], 0, HAND_MM, HAND_COLOR))
        counts = {name: sum(1 for it in items if it["kind"] == name) for name in KINDS}
        for name in KINDS:
            for _ in range(PER_KIND - counts[name]):
                occupied = np.zeros((H, W), np.uint8)
                for it in items:
                    occupied |= shape_mask(it)
                u, v, angle = place(rng, occupied, lambda c, a, name=name: shape_mask(item(name, c, a, 0, (0, 0, 0))))
                items.append(make_item(rng, name, (u, v), angle))
        scene, color = render(items, 100 + i, floor, pattern)
        add_decoys(rng_decoy, color, [it["c"] for it in items])
        cv2.imwrite(str(SAVE_DIR / f"color_{i:03d}.png"), color)
        cv2.imwrite(str(SAVE_DIR / f"depth_{i:03d}.tiff"), scene)
    print(f"연습용 사진 {SHOTS}장 저장:", SAVE_DIR.resolve())
    print("실습 3 연습: python 2_crop_blobs.py sample / 실습 4 연습: python 3_label_blobs.py sample / 실습 5 연습: python 4_review_labels.py sample")


if __name__ == "__main__":
    main()
