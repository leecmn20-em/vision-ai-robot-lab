"""D4 t18 — 모델이 낸 손실 다섯 가지를 더한다. 2_train_maskrcnn.py의 `loss = sum(model(images, targets).values())` 줄과 같다.

실행: python t18_loss_sum.py
"""

# 모델에 사진과 정답을 같이 넣으면 손실 다섯 가지를 딕셔너리로 낸다 (연습 데이터의 첫 스텝 값. 2a_one_step.py가 화면에 낸다)
losses = {"loss_objectness": 0.24, "loss_rpn_box_reg": 0.01, "loss_classifier": 2.32, "loss_box_reg": 0.95, "loss_mask": 5.07}
# TODO(빈칸): 다섯 값을 모두 더한다.
# 사용법: 딕셔너리.values()는 값만 꺼낸다. sum()은 더한다. 예: sum({"a": 1, "b": 2}.values())는 3.
total = ____
biggest = max(losses, key=losses.get)
print(f"손실 합 {total:.2f}")
print(f"가장 큰 손실: {biggest} {losses[biggest]:.2f} "
      f"(합의 {losses[biggest] / total:.0%})")
