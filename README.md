# 비전AI 로봇실습 · 실습 코드

날마다 쓸 코드와 실습 안내가 `code/D1`~`code/D9` 폴더에 있다.
강사의 지시에 따라 README.md를 읽으며 실습을 진행한다.


| 날 | 폴더 | 오늘 하는 일 |
|---|---|---|
| D1 | [code/D1](code/D1/README.md) | 실습 장비 구성, depth map 저장·읽기, 노이즈 재기, 노출·표면 평활화를 코드로 바꾸기, 중앙값 필터와 SOR·ROR 점군 필터로 노이즈 줄이기 |
| D2 | [code/D2](code/D2/README.md) | 바닥을 빼고 물체 찾기 |
| D3 | [code/D3](code/D3/README.md) | 라벨링 |
| D4 | [code/D4](code/D4/README.md) | 전이학습(이미 학습된 검출 모델을 우리 물체 사진으로 다시 학습) |
| D5 | [code/D5](code/D5/README.md) | 1단계: 검출하고 목표 물체 고르기 |
| D6 | [code/D6](code/D6/README.md) | 2단계: 카메라 좌표를 로봇 좌표로 바꾸기 |
| D7 | [code/D7](code/D7/README.md) | 3단계: 모션 |
| D8 | [code/D8](code/D8/README.md) | 4단계: 그리퍼 통합 |
| D9 | [code/D9](code/D9/README.md) | 통합 시연, 결과보고서 PPT와 발표평가 |

## 틀린 검출 줄이기: 다시 찍고 다시 학습 (D4 이후)

D4 평가에서 찾은 틀린 검출(오검출·미검출·오분류)을 줄일 때 아래 순서를 반복한다. 틀린 종류마다 무엇을 할지와 주의할 점은 [D4 README 「틀린 검출 줄이기」](code/D4/README.md#틀린-검출-줄이기-다시-찍기-라벨-고치기-다시-학습-시간표-밖)에 있다.

| 상황 | 할 단계 |
|---|---|
| 사진을 더 찍는다 (오검출·미검출, 헷갈리는 짝) | 0 → 1\~4 → 5\~7 전부 |
| 라벨만 틀렸다 (review 그림에 다른 물체가 섞임) | 0 → 4 → 5\~7 (찍기·자르기·라벨 붙이기 건너뜀) |
| SCORE_MIN만 바꾼다 | `detector.py`를 고치고 `python 3_evaluate.py`만 (다시 학습 없음) |

**0. 지난 결과 보관** (`code/D4`). 두 번째부터는 `_v1`을 `_v2`, `_v3`으로 바꾼다. `error_cases.csv`는 이미 있으면 새로 쓰지 않으므로 이름을 꼭 바꾼다.

```bash
cp model.pt model_v1.pt
mv results results_v1
mv error_cases.csv error_cases_v1.csv
```

**1\~4. 더 찍고 라벨 붙이기** (`code/D3`). 로봇은 홈 포즈에 두고, 카메라와 작업대는 처음 찍을 때 그대로 둔다(빈 작업대 사진을 처음 것으로 쓴다). 촬영은 조에서 노트북 한 대로만 한다.

```bash
python 1_capture_shots.py    # Enter = 한 장(약 7초, 손 빼기), q = 끝. 번호는 이어서 붙는다
python 2_crop_blobs.py       # 새 사진만 자른다
python 3_label_blobs.py      # 숫자 = 클래스, x = 제외, z = 되돌리기. 남은 contour부터 이어 한다
python 4_review_labels.py    # review 그림에 섞인 npz는 맞는 labels 폴더로 옮기고 다시 실행
```

- `x`로 빼면 그 사진이 학습에서 통째로 빠진다.

**5\~7. 다시 학습하고 비교** (`code/D4`)

```bash
python 1_export_dataset.py   # D3 라벨 → 학습 파일
python 2_train_maskrcnn.py   # model.pt를 덮어쓴다. 처음 학습만큼 걸린다
python 3_evaluate.py         # results/summary.txt
python 3b_per_class.py       # results/per_class.txt, error_cases.csv
python 5_score_curve.py      # 새 모델의 SCORE_MIN
```

`results/summary.txt`, `results/per_class.txt`를 `results_v1`의 같은 파일과 비교한다. 줄이려던 틀린 종류가 줄었는지, 다른 종류가 늘지 않았는지 본다.

## 필요한 것

실습 노트북에는 아래가 미리 설치돼 있다. D1 아침에 설치가 아니라 확인만 한다(D1 README 「0. 준비」).

- 64비트 Python 3.10 또는 3.11. Mech-Eye Python API가 3.11까지만 된다. 3.12 이상만 있으면 3.11을 따로 깔고, 안내의 `python`을 모두 `py -3.11`로 바꿔 친다(D1 README 0-1).
- Mech-Eye SDK(카메라 제조사가 주는 프로그램 모음, Mech-Eye Viewer 포함)와 패키지 `MechEyeAPI`(2.x), `opencv-python`, `numpy`(D1 README 0-2, 0-3).
- D4부터 GPU판 `torch`, `torchvision`(그래픽카드로 학습을 빠르게 돌리는 판). D4 실습 1에서 설치한다(D4 README).
- Git(저장소 받기와 매일 아침 고친 내용 받기).

명령은 Windows PowerShell에 친다. 안내의 명령 칸 이름이 `bash`로 보여도 PowerShell에 그대로 친다.

## 처음 한 번: 저장소 받기

D1 아침에 노트북마다 한 번 한다.

```bash
git clone https://github.com/nickjeong-michelo/vision-ai-robot-lab.git
cd vision-ai-robot-lab
```

실습 파일은 그날 폴더 안에서 실행한다. D1이면 이어서 `cd code/D1`을 한다. 다른 폴더에서 `python 4_depth_click.py`처럼 실행하면 「can't open file … No such file or directory」가 나온다.

## 매일 아침: 고친 내용 받기

강사가 README나 코드를 고치면 저장소에 올린다. 실습을 시작하기 전에 받는다. 빈칸을 채운 파일이 있으면 `git pull`이 「local changes would be overwritten」을 띄우고 멈춘다. 그러니 내 변경을 `git stash`로 잠시 빼 두고 받은 뒤 되돌린다.

```bash
git stash
git pull
git stash pop
```

- 고친 파일이 없는 날에는 `git stash`가 「No local changes to save」, `git stash pop`이 「No stash entries found」를 출력한다. 오류가 아니니 무시하고 다음 줄로 간다.
- `git stash pop`에서 충돌(conflict, 같은 줄을 나와 강사가 다르게 고쳐 Git이 합치지 못한 상태)이 나면 직접 풀지 말고 강사에게 말한다.
- 찍은 사진과 depth(`captures/`), 학습한 모델(`*.pt`), 데이터셋(`dataset/`), 날마다 만드는 결과 파일(`labels/`, `target.json`, `robot.json`, `run_log.csv` 같은 것)은 `.gitignore`(Git이 무시할 파일 목록)에 들어 있어 저장소에 올라가지 않고 `git pull`과도 부딪히지 않는다. 조원에게 나눌 때는 강사 안내를 따른다.

## 폴더 구조

날마다 앞 날 폴더의 파일을 `../D3/find_objects.py`, `../D6/robot.json`처럼 읽는다. `code/` 안의 폴더 이름과 위치를 바꾸지 않는다.

| 만드는 날 | 파일 | 쓰는 날 |
|---|---|---|
| D3 | 클래스별로 나눈 contour 사진(`labels/`) | D4 |
| D4 | 학습한 모델 `model.pt` | D5부터(복사해서 쓴다) |
| D5 | 목표 물체 `target.json` | D6 |
| D6 | 로봇 좌표 `base_target.json`, 로봇 설정 `robot.json`, `robot_io.py` | D7, D8 |
| D7 | 놓을 곳 `place.json` | D8 |
| D8 | 실행 기록 `run_log.csv` | D9 |

## 카메라·로봇 없이 연습

카메라와 로봇은 조에 1대다. 차례를 기다리는 동안에는 연습 파일로 같은 실습을 한다. 대부분의 날은 `python 0_make_sample.py`로 연습 영상을 만들고, 실행 명령 끝에 `sample`을 붙인다(예: `python 2_pick_target.py sample`). 연습 결과는 `captures/sample/`처럼 따로 생겨 실제로 찍은 파일을 건드리지 않는다. 명령은 날마다 조금 다르니 그날 README를 따른다.

## 잘 안 될 때

날마다 README 맨 아래 「잘 안 될 때」 표에 오류 문구별로 할 일이 있다. 표에 없는 오류는 메시지 전체를 복사해 강사에게 보여 준다.

## 큰 파일

- Mech-Eye SDK: 실습 노트북에 이미 깔려 있다. 없을 때만 강사에게 알리고 받는다(설치 파일이 커서 수업 시간 안에 끝나지 않는다).
- GPU판 torch: D4 실습 1에서 설치한다. 설치 파일이 커서 인터넷이 느리면 오래 걸린다.
- 사전학습 가중치(공개 사진으로 미리 학습해 둔 모델의 숫자들, 약 170 MB): D4에서 처음 학습할 때 torchvision이 인터넷에서 받는다.
- 예비 model.pt와 예비 라벨 데이터: D4 학습이 안 됐을 때 쓴다. 저장소에는 없고 강사가 나눠 준다. 둘 위치는 D4·D5 README에 적혀 있다.
