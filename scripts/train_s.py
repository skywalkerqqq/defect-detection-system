"""yolov8s 加强档训练（不改动 models/best.pt，产出 runs/defect_s）。

workers=0：Windows 下 dataloader 子进程在本沙箱环境会卡死（spawn 后无响应），
主进程内加载数据实测 ~8 it/s，已够用。
"""
from ultralytics import YOLO

m = YOLO("yolov8s.pt")
m.train(data="data/neu_det/dataset.yaml", epochs=80, imgsz=640, batch=16,
        project="runs", name="defect_s", exist_ok=True,
        patience=20, workers=0, cache=False, seed=0, device=0,
        lr0=0.01, lrf=0.01, mosaic=1.0, close_mosaic=12,
        scale=0.5, translate=0.1, fliplr=0.5, flipud=0.2)
print("TRAIN_S_DONE")
