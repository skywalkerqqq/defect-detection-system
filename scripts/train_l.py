"""yolov8l@640 训练（WBF 集成的第 4 成员，补「大容量」多样性维度）。

说明：集成里已有 m@800 提供「分辨率」多样性，s@640 提供「轻量」多样性，
本模型补「更大容量」维度（43.7M 参数），错误模式与前三个不重叠，利于 WBF 融合。

产出 runs/detect/runs/defect_l/，不改动 models/best.pt。
"""
from ultralytics import YOLO

m = YOLO("yolov8l.pt")
m.train(
    data="data/neu_det/dataset_m.yaml",
    epochs=150, imgsz=640, batch=6,
    project="runs", name="defect_l", exist_ok=True,
    patience=40, workers=0, cache="ram", seed=0, device=0,
    lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3,
    momentum=0.937, weight_decay=0.0005,
    mosaic=1.0, close_mosaic=15,
    mixup=0.1, erasing=0.0,
    scale=0.5, translate=0.1, fliplr=0.5, flipud=0.2,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,
    box=7.5, cls=0.5, dfl=1.5,
    amp=True,
)
print("TRAIN_L_DONE")
