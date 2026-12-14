"""D2 실습 3 — 높이 맵에서 물체 덩어리를 찾아 물체마다 중심·depth·높이·각도를 출력한다.

실행: python 3_find_objects.py   (1_capture_pair.py를 먼저 실행한다)
연습: python 3_find_objects.py sample   (카메라 없이. python 0_make_sample.py가 만든 captures/sample의 연습 영상을 쓰고, 결과도 captures/sample 폴더에 쓴다)
결과: 터미널에 물체 표와 opening 전·후 마스크 칸 수, captures/mask.png(opening 뒤), captures/mask_raw.png(H_MIN만 적용한 opening 전), captures/objects.png, captures/objects.json. 아무 키나 누르면 창이 닫힌다
- 실행할 때마다 H_MIN, MIN_AREA, 찾은 개수를 captures/threshold_log.csv 끝에 덧붙인다.
- 이름을 붙여 실행하면(python 3_find_objects.py center 또는 edge) 물체 표를 captures/objects_center.json이나 objects_edge.json에, 그림을 objects_center.png나 objects_edge.png에 저장한다. threshold_log.csv, mask.png, mask_raw.png, objects.png, objects.json은 건드리지 않는다.
- 연습(sample)은 위 파일을 모두 captures/sample 폴더 안에 쓰고, 실제 captures 파일은 건드리지 않는다. sample과 center(또는 edge)를 함께 줄 수도 있다.
  연습 center, edge는 captures/sample/scenes/center_depth.tiff, edge_depth.tiff(물체 하나만 가운데·가장자리에 놓은 연습 장면)를 읽는다.
- 빈칸 두 줄은 t05_mask.py, t09_min_area.py에서 채운 줄과 같다.
- D3 find_objects.py가 이 함수를 고쳐 쓴다.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from submit import PLACED_COUNT, num

H_MIN = 10.0  # mm. 바닥보다 이만큼 넘게 높으면 물체로 본다
MIN_AREA = 1500  # px. 이보다 작은 덩어리는 버린다
KERNEL = np.ones((5, 5), np.uint8)  # 작은 점 지우기(opening)에 쓰는 5×5 네모. 이보다 작은 점이 지워진다


def long_side_angle(w: float, h: float, angle: float) -> float:
    """minAreaRect의 각도를 '긴 변 방향, −90°~90°'로 바꾼다. 화면에서 +는 시계 방향.

    OpenCV 버전마다 minAreaRect의 각도 범위와 w·h 기준이 달라서 하나로 맞춘다.
    """
    if w < h:
        angle += 90
    return (angle + 90) % 180 - 90


def inside_larger(obj: dict, objects: list[dict]) -> bool:
    """obj의 윤곽이 더 큰 덩어리의 볼록 껍질 안에 모두 들어가면 True. 볼록 껍질 = 윤곽을 모두 포함하는 가장 작은 다각형.

    윗면에 검은 라벨이 붙은 물체는 라벨 부분 depth가 비어, 라벨 안쪽이 따로 덩어리로 잡힌다.
    이런 조각은 큰 물체의 일부라서 물체 목록에서 뺀다.
    """
    for other in objects:
        if other["area"] <= obj["area"]:
            continue
        hull = cv2.convexHull(other["contour"])
        if all(cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in obj["contour"][:, 0]):
            return True
    return False


def find_objects(floor: np.ndarray, depth: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """바닥 depth와 장면 depth로 물체를 찾는다. (물체 목록, 마스크)를 돌려준다."""
    valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)
    height = np.where(valid, floor - depth, 0).astype(np.float32)

    # TODO(빈칸 1): 높이가 H_MIN보다 큰 칸은 255, 나머지는 0인 uint8 마스크를 만든다. t05와 같다. 끝에 .astype(np.uint8)이 필요하다.
    # 사용법: ((a > 3) * 7).astype(np.uint8) → 3보다 큰 칸은 7, 나머지는 0인 uint8 배열. 예: ((a < 3) * 100).astype(np.uint8)
    mask = ((height>H_MIN)*255).astype(np.uint8)
    if mask.dtype != np.uint8:
        raise SystemExit(f"빈칸 1의 mask가 uint8이 아니라 {mask.dtype}입니다. t05처럼 .astype(np.uint8)를 붙이세요.")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # TODO(빈칸 2): 면적이 MIN_AREA보다 작은 덩어리는 건너뛴다. t09와 같다.
        if area<MIN_AREA:
            continue
        rect = cv2.minAreaRect(contour)
        (u, v), (w, h), angle = rect
        region = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(region, [contour], -1, 255, cv2.FILLED)
        inside = (region > 0) & valid
        if not inside.any():
            continue
        objects.append({
            "u": u,
            "v": v,
            "z": float(np.median(depth[inside])),  # 중심 한 점 대신 덩어리 안 중앙값
            "height": float(np.median(height[inside])),
            "angle": long_side_angle(w, h, angle),
            "area": area,
            "contour": contour,
            "rect": rect,
        })
    objects = [o for o in objects if not inside_larger(o, objects)]  # 큰 물체 안쪽 조각은 뺀다
    objects.sort(key=lambda o: (o["v"], o["u"]))  # 위에서 아래 순서로 번호를 붙인다
    return objects, mask


def draw(color: np.ndarray, objects: list[dict]) -> np.ndarray:
    out = color.copy()
    for i, o in enumerate(objects):
        corners = cv2.boxPoints(o["rect"]).astype(np.int32)
        cv2.drawContours(out, [o["contour"]], -1, (0, 255, 0), 2)
        cv2.polylines(out, [corners], True, (0, 0, 255), 2)
        center = (round(o["u"]), round(o["v"]))
        cv2.circle(out, center, 6, (0, 0, 255), -1)
        cv2.putText(out, f"#{i} {o['angle']:.0f}deg", (center[0] + 10, center[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def print_threshold_summary(log: Path) -> None:
    """threshold_log.csv의 마지막 줄(우리 조 값)과, 찾은 개수가 submit.py의 PLACED_COUNT와 맞은 H_MIN·MIN_AREA의 가장 작은 값과 가장 큰 값을 출력한다."""
    with log.open(newline="") as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]
    print(f"마지막 실행(우리 조 값): H_MIN={last['h_min_mm']} mm, MIN_AREA={last['min_area_px']} px, 찾은 개수 {last['count']}개")
    placed = num(PLACED_COUNT)  # '3'처럼 따옴표를 붙여 넣어도 숫자로 읽는다
    if placed is None:
        print("submit.py의 PLACED_COUNT에 놓은 물체 수를 넣고 다시 실행하면 개수가 맞은 값의 범위를 출력한다.")
        return
    good = [r for r in rows if int(r["count"]) == placed]
    for col, name in (("h_min_mm", "H_MIN"), ("min_area_px", "MIN_AREA")):
        values = sorted(float(r[col]) for r in good)
        found = f"{values[0]:g} ~ {values[-1]:g}" if values else "아직 없음"
        print(f"  개수가 {placed:g}개로 맞은 {name}: {found} ({len(rows)}번 실행 중 {len(good)}번)")


def save_results(cap: Path, name: str, objects: list[dict]) -> None:
    """물체 표를 <cap>/<name>.json에 저장한다. 이름이 objects(실행 인자 없음)일 때만 H_MIN, MIN_AREA, 개수를 threshold_log.csv에 덧붙인다."""
    rows = [{"u_px": o["u"], "v_px": o["v"], "z_mm": o["z"], "height_mm": o["height"], "angle_deg": o["angle"], "area_px": o["area"]} for o in objects]
    (cap / f"{name}.json").write_text(json.dumps({"h_min_mm": H_MIN, "min_area_px": MIN_AREA, "objects": rows}, indent=2))
    if name != "objects":
        return
    log = cap / "threshold_log.csv"
    new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["h_min_mm", "min_area_px", "count"])
        writer.writerow([H_MIN, MIN_AREA, len(objects)])
    print_threshold_summary(log)


def main() -> None:
    name = "objects"
    args = [a for a in sys.argv[1:] if a != "sample"]
    practice = len(args) < len(sys.argv) - 1  # 카메라 없이 연습: 실제로 찍은 captures 파일은 건드리지 않는다
    cap = Path("captures/sample") if practice else Path("captures")
    if len(args) > 1:
        raise SystemExit(f"실행 인자는 하나만 쓴다(입력: {' '.join(args)}). python 3_find_objects.py center처럼 쓴다.")
    if args:
        if args[0] not in ("center", "edge"):
            raise SystemExit(f"실행 인자는 center나 edge만 쓴다(입력: {args[0]}). 실습 3은 인자 없이 python 3_find_objects.py로 실행한다(연습은 python 3_find_objects.py sample).")
        name = f"objects_{args[0]}"
    scene_dir = cap / "scenes" if practice and name != "objects" and (cap / "scenes" / f"{args[0]}_depth.tiff").exists() else None  # 연습 center, edge는 물체 하나만 놓은 장면을 쓴다
    paths = [cap / "floor_depth.tiff",
             scene_dir / f"{args[0]}_depth.tiff" if scene_dir else cap / "scene_depth.tiff",
             scene_dir / f"{args[0]}_color.png" if scene_dir else cap / "scene_color.png"]
    missing = [p for p in paths if not p.exists()]
    if missing:
        how = "python 0_make_sample.py를 먼저 실행하세요" if practice else "1_capture_pair.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 3_find_objects.py sample로 연습합니다"
        raise SystemExit(f"{', '.join(p.as_posix() for p in missing)}가 없습니다. {how}. 터미널이 code/D2 폴더(cd code/D2)인지도 확인하세요.")
    floor = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(paths[1]), cv2.IMREAD_UNCHANGED)
    color = cv2.imread(str(paths[2]))
    if floor is None or depth is None or color is None:
        raise SystemExit(f"{cap.as_posix()} 폴더의 영상을 읽지 못했습니다. 1_capture_pair.py(카메라) 또는 0_make_sample.py(연습 영상)를 다시 실행하세요.")
    if floor.shape != depth.shape or color.shape[:2] != depth.shape:
        raise SystemExit("영상 크기가 서로 다릅니다. 강사에게 알려 주세요.")

    objects, mask = find_objects(floor, depth)
    valid = np.isfinite(floor) & np.isfinite(depth) & (floor > 0) & (depth > 0)
    raw = (np.where(valid, floor - depth, 0) > H_MIN).astype(np.uint8) * 255  # opening 전 마스크: H_MIN만 적용했다
    print(f"opening 전 마스크 {int((raw > 0).sum())} px, opening 뒤 {int((mask > 0).sum())} px")
    print(f"찾은 물체: {len(objects)}개  (H_MIN={H_MIN} mm, MIN_AREA={MIN_AREA} px)")
    print(" #      u      v   Z(mm)  높이(mm)  각도(°)  면적(px)")
    for i, o in enumerate(objects):
        print(f"{i:2d} {o['u']:6.1f} {o['v']:6.1f} {o['z']:7.1f} {o['height']:9.1f} {o['angle']:8.1f} {o['area']:9.0f}")

    result = draw(color, objects)
    if name == "objects":
        cv2.imwrite(str(cap / "mask.png"), mask)
        cv2.imwrite(str(cap / "mask_raw.png"), raw)
        cv2.imwrite(str(cap / "objects.png"), result)
        saved = f"{cap.as_posix()}/mask.png, {cap.as_posix()}/mask_raw.png, {cap.as_posix()}/objects.png"
    else:  # center, edge 실행은 제출물 mask.png, objects.png를 덮어쓰지 않는다
        cv2.imwrite(str(cap / f"{name}.png"), result)
        saved = f"{cap.as_posix()}/{name}.png"
    save_results(cap, name, objects)
    print(f"저장: {saved}, {cap.as_posix()}/{name}.json")
    cv2.namedWindow("objects", cv2.WINDOW_NORMAL)
    s = min(1000 / result.shape[1], 640 / result.shape[0])  # 창이 작게 뜨지 않게 화면에 맞춰 키운다
    cv2.resizeWindow("objects", int(result.shape[1] * s), int(result.shape[0] * s))
    cv2.imshow("objects", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
