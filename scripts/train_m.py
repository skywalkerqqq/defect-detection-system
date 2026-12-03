"""yolov8m 冲刺训练（F-03 链路不变，仅换容量/轮数/分辨率）。

产出 runs/detect/runs/defect_m/，不改动 models/best.pt，验收通过后由 CLI 复制注册。
"""
from ultralytics import YOLO

m = YOLO("yolov8m.pt")
m.train(
    data="data/neu_det/dataset_m.yaml",
    epochs=120, imgsz=640, batch=8,
    project="runs", name="defect_m", exist_ok=True,
    patience=30, workers=0, cache=False, seed=0, device=0,
    lr0=0.008, lrf=0.012, cos_lr=True,
    mosaic=1.0, close_mosaic=15,
    hsv_h=0.012, hsv_s=0.45, hsv_v=0.45,
    scale=0.45, translate=0.08, fliplr=0.5, flipud=0.25,
    erasing=0.0,
)
print("TRAIN_M_DONE")
