"""D1 t15 — 실행할 때 적은 값(명령줄 인자)을 받는다.

실행: python t15_argv.py 5
"""

import sys

print("sys.argv:", sys.argv)  # [파일 이름, 첫 번째 인자, ...]. 모두 글자다
if len(sys.argv) < 2:
    raise SystemExit("장 수를 적어 주세요. 예: python t15_argv.py 5")

# TODO(빈칸): 첫 번째 인자(글자)를 정수로 바꾼다.
count = int(sys.argv[1])
for i in range(count):
    print(f"depth_{i:03d}.tiff")
