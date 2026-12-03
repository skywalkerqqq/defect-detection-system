"""yolov8m warm-start @800 冲 0.85/0.55（修正 boost 的学习率错误）。

策略：
  - 起点：models/best.pt（v1.3.0 yolov8m 在 NEU-DET 上 120ep 已收敛），非 COCO 权重。
  - 分辨率：640 -> 800（NEU-DET 原图仅 200x200，升分辨率让 crazing 细裂纹更清晰，
    同时拉动 mAP50-95 定位精度）。
  - 调度：SGD（yolov8 默认），lr0=0.01 + cos_lr + warmup 3ep（boost 用 AdamW lr0=0.001 太慢）。
  - 数据：dataset_m.yaml（splits_m：train 1386 + monitor 120，test 240 冻结不动）。
  - 产出 runs/defect_target/，不改动 models/best.pt，验收后由 CLI 注册。
"""
from ultralytics import YOLO

m = YOLO("models/best.pt")
m.train(
    data="data/neu_det/dataset_m.yaml",
    epochs=200, imgsz=800, batch=6,
    project="runs", name="defect_target", exist_ok=True,
    patience=50, workers=0, cache="ram", seed=0, device=0,
    lr0=0.01, lrf=0.01, cos_lr=True, warmup_epochs=3,
    momentum=0.937, weight_decay=0.0005,
    mosaic=1.0, close_mosaic=15,
    mixup=0.1, erasing=0.0,
    scale=0.5, translate=0.1, fliplr=0.5, flipud=0.2,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,
    box=7.5, cls=0.5, dfl=1.5,
    amp=True,
)
print("TRAIN_TARGET_DONE")
