"""续跑 yolov8m 冲刺：从 last.pt（含优化器状态）恢复到 epochs=120。

上次在 epoch 101 因宿主会话结束被中断；此处 resume 补齐剩余 19 轮。
产出仍写 runs/detect/runs/defect_m/，不改动 models/。
"""
from ultralytics import YOLO

m = YOLO("runs/detect/runs/defect_m/weights/last.pt")
m.train(resume=True)
print("RESUME_M_DONE")
