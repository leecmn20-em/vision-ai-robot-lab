## Environment

- Python 3.11

- Use venv in project root. It (maybe) have all libraries for this problems.

## Problems

### Problem 1

**문제 1 : depth map으로 물체를 찾는 처리 순서를 작성하시오. (25점)**

[depth map 물체 찾기 처리 순서 작성]

eye-in-hand 카메라를 홈 포즈에 두고 빈 작업대 depth map(floor)과 물체를 놓은 depth map(scene)을 찍었다.

두 장은 같은 크기의 2차원 배열이며 단위는 mm이고, 측정되지 않은 픽셀은 NaN이다.

두 장으로 물체마다 중심 픽셀 (u, v)와 각도를 구하는 처리 순서를 작성하시오.

단계마다 쓰는 식이나 OpenCV 함수, 기준값을 함께 쓴다. (높이 문턱 5 mm, 작은 점 지우기 5×5 px 네모, 최소 면적 500 px을 쓴다.)



쓸 수 있는 함수

cv2.minAreaRect(), np.isfinite(), cv2.findContours(), cv2.boundingRect(), cv2.imread(..., cv2.IMREAD_UNCHANGED), cv2.contourArea(), np.where(), cv2.morphologyEx(..., cv2.MORPH_OPEN), cv2.morphologyEx(..., cv2.MORPH_CLOSE), .astype(np.uint8)

### Problem 2

**문제 2 :학습 데이터의 라벨 기준과 학습용·검증용 나누기 방법을 작성하시오. (25점)**

[라벨 기준서 및 데이터 나누기 작성]



집을 물체와 섞어 둘 물체를 연속 촬영으로 여러 묶음 찍었다.

1번 문제의 방법으로 만든 덩어리(마스크)마다 학생이 숫자 키로 클래스만 붙여 Mask R-CNN 학습 데이터를 만든다.

다음을 포함하여 라벨 기준서와 학습용(train)·검증용(val) 나누기 방법을 작성하시오.

• 클래스 번호 정하기

• 촬영할 때 지킬 조건

• 학습에서 뺄 덩어리와 사진, 그리고 빼는 이유

• train·val을 나누는 단위와 그렇게 나누는 이유



쓸 수 있는 함수

np.savez_compressed(), cv2.drawContours(..., cv2.FILLED), cv2.boundingRect()

### Problem 3

**문제 3 : 검출 모델을 전이학습하고 검증 결과를 판정하는 방법을 작성하시오. (30점)**



COCO로 사전학습한 torchvision Mask R-CNN을 2번 문제의 데이터로 전이학습한다.

물체 클래스는 4종이다. 검증용 사진에서 모델 마스크와 정답 마스크를 비교해 검출마다 정검출·오분류·미검출·오검출로 나눈다.

점수 문턱(SCORE_MIN)을 0.3, 0.5, 0.9로 바꿔 결과를 비교한다.



다음을 작성하시오.

• 전이학습에서 그대로 쓰는 부분과 바꾸는 부분

• 모델 검출과 정답을 같은 물체로 보는 조건과 네 가지 판정 기준

• 점수 문턱을 올리거나 내릴 때 미검출·오검출 수가 바뀌는 방향과 이유



쓸 수 있는 함수

loss.backward(), MaskRCNNPredictor(), np.logical_or(), [torch.no](http://torch.no)\_grad(), maskrcnn_resnet50_fpn(weights=...), optimizer.step(), FastRCNNPredictor(), np.logical_and(), torch.optim.SGD(), [optimizer.zero](http://optimizer.zero)\_grad(), np.mean()

### Problem 4

**문제 4 : 실습 시스템 구성과 데이터 흐름을 작성하시오. (20점)**



비전 픽앤플레이스 실습 장비는 협동로봇(HCR-3A), 3D 카메라(Mech-Eye NANO-GL), 노트북으로 이루어진다. 카메라는 로봇 손목에 달려 있다.

장치 사이의 연결과 카메라 설치 방식을 「장치 ↔ 장치: 연결 방식」처럼 한 줄에 하나씩 쓰고, 카메라로 찍은 사진이 로봇 명령이 되기까지의 데이터 흐름을 단계마다 다음 단계로 넘기는 값과 함께 작성하시오.

또 카메라를 정해 둔 홈 포즈에서만 찍는 이유와, 픽셀을 로봇 좌표로 바꿀 때 필요한 두 값의 이름을 쓰시오.



쓸 수 있는 함수

np.median(), o3d.geometry.PointCloud(), cv2.minAreaRect(), 행렬곱 @, np.meshgrid(), cv2.imwrite(), [o3d.io](http://o3d.io).write_point_cloud()

## Documents

You can refer to the codes in `/code/` to follow the problems. That codes are for practices of this and far problems.

## Directories

All results from these would be under `/eval/`.