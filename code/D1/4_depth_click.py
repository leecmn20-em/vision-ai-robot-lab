"""D1 4_depth_click — 컬러 영상에서 클릭한 점의 depth와, 드래그한 네모 영역의 depth 중앙값을 출력한다.

실행: python 4_depth_click.py   (2_capture.py를 먼저 실행해 captures 폴더를 만든다)
연습: python 4_depth_click.py sample   (카메라 없이. python 0_make_sample.py가 만든 captures/sample의 연습 영상을 쓰고, 값은 captures/sample/clicks.csv에 쓴다)
조작: 마우스 오른쪽 버튼 클릭 = 바닥 점의 Z, 왼쪽 버튼 클릭 = 그 점의 Z, 왼쪽 버튼 드래그 = 네모 영역의 Z 중앙값, q 또는 Esc = 종료
결과: 잰 값을 captures/clicks.csv(연습이면 captures/sample/clicks.csv)에 한 줄씩 덧붙인다. 물체 이름은 2_capture.py에 준 이름이다.
- 빈칸 1은 t11_pick.py, 빈칸 2는 t13_roi.py와 같은 내용이다.
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PRACTICE = len(sys.argv) > 1 and sys.argv[1] == "sample"  # 카메라 없이 연습: 실제로 찍은 captures/color.png는 건드리지 않는다
CAP = Path("captures/sample") if PRACTICE else Path("captures")
if not ((CAP / "color.png").exists() and (CAP / "depth.tiff").exists()):
    how = "python 0_make_sample.py를 먼저 실행하세요" if PRACTICE else "2_capture.py를 먼저 실행하세요. 카메라가 없으면 python 0_make_sample.py 다음 python 4_depth_click.py sample로 연습합니다"
    raise SystemExit(f"{CAP} 폴더에 color.png, depth.tiff가 없습니다. {how}. 터미널이 code/D1 폴더인지도 확인하세요.")
if "_" * 4 in Path(__file__).read_text(encoding="utf-8"):  # 빈칸은 클릭할 때 쓰여서, 그냥 두면 창이 뜬 뒤에야 멈춘다
    raise SystemExit("빈칸 두 곳(점의 Z, 영역의 Z 중앙값)을 먼저 채우세요. 빈칸 1은 t11_pick.py, 빈칸 2는 t13_roi.py와 같습니다.")
color = cv2.imread(str(CAP / "color.png"))
depth = cv2.imread(str(CAP / "depth.tiff"), cv2.IMREAD_UNCHANGED)  # float32, mm
if color.shape[:2] != depth.shape:
    raise SystemExit(f"컬러 {color.shape[:2]}와 depth {depth.shape} 크기가 다릅니다. 강사에게 알려 주세요.")

RED = (0, 0, 255)
GREEN = (0, 255, 0)
LOG = CAP / "clicks.csv"
LOG_FIELDS = ["name", "shot", "kind", "u0", "v0", "u1", "v1", "z_mm", "valid_pct"]
info = CAP / "capture.json"
shot_info = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
NAME = shot_info.get("name", "noname")
SHOT = shot_info.get("shot", "")  # 2_capture.py로 찍은 시각. submit.py는 마지막 촬영의 클릭만 쓴다
start = None  # 마우스를 누른 자리


def save_row(kind, u0, v0, u1, v1, z, valid_pct):
    """잰 값 한 줄을 clicks.csv에 덧붙인다."""
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        row = dict(name=NAME, shot=SHOT, kind=kind, u0=u0, v0=v0, u1=u1, v1=v1, z_mm=round(float(z), 1), valid_pct=valid_pct)
        writer.writerow(row)


def show_point(u, v, kind="point"):
    # TODO(빈칸 1): 클릭한 점 (u, v)의 depth를 꺼낸다. 배열은 [세로, 가로] 순서다.
    z = depth[v,u]
    if not np.isfinite(z) or z <= 0:
        print(f"u={u}, v={v}: 빈 픽셀(depth를 못 잰 픽셀). 바로 옆을 다시 누르거나, 윗면은 드래그해 영역 중앙값을 쓴다")
        return
    print(f"{kind} u={u}, v={v}, Z={z:.1f} mm")
    mark = GREEN if kind == "floor" else RED
    cv2.circle(color, (u, v), 5, mark, -1)
    cv2.putText(color, f"{z:.0f}mm", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mark, 2)
    save_row(kind, u, v, u, v, z, 100)


def show_region(u0, v0, u1, v1):
    u0, u1 = sorted((u0, u1))
    v0, v1 = sorted((v0, v1))
    roi = depth[v0:v1, u0:u1]
    valid = np.isfinite(roi) & (roi > 0)
    if not valid.any():
        print("영역 안에 잰 픽셀이 없습니다")
        return
    # TODO(빈칸 2): 잰 픽셀만 모아 가운데 값을 구한다.
    median = np.nanmedian(roi)
    print(f"영역 u={u0}~{u1}, v={v0}~{v1}: Z 중앙값 {median:.1f} mm, 잰 픽셀 {valid.mean():.0%}")
    cv2.rectangle(color, (u0, v0), (u1, v1), RED, 2)
    cv2.putText(color, f"{median:.0f}mm", (u0, v0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
    save_row("region", u0, v0, u1, v1, median, round(float(valid.mean()) * 100))


def on_mouse(event, u, v, flags, param):
    global start
    if event == cv2.EVENT_RBUTTONDOWN:
        show_point(u, v, "floor")
    elif event == cv2.EVENT_LBUTTONDOWN:
        start = (u, v)
    elif event == cv2.EVENT_LBUTTONUP and start is not None:
        u0, v0 = start
        start = None
        if abs(u - u0) <= 3 and abs(v - v0) <= 3:  # 거의 안 움직였으면 클릭
            show_point(u, v)
        else:
            show_region(u0, v0, u, v)


print(f"물체 이름: {NAME}. 바닥은 마우스 오른쪽 버튼 클릭, 윗면은 왼쪽 버튼 드래그")
cv2.namedWindow("color", cv2.WINDOW_NORMAL)
s = min(1000 / color.shape[1], 640 / color.shape[0])  # 창이 작게 뜨지 않게 화면에 맞춰 키운다
cv2.resizeWindow("color", int(color.shape[1] * s), int(color.shape[0] * s))
cv2.setMouseCallback("color", on_mouse)
while True:
    cv2.imshow("color", color)
    if cv2.waitKey(30) in (ord("q"), 27):
        break
cv2.destroyAllWindows()
