"""TTA / 分辨率增益探测（workers=0 规避 Windows spawn 死锁）。"""
from ultralytics import YOLO

m = YOLO("models/best.pt")

print("--- no-TTA ---", flush=True)
r1 = m.val(data="data/neu_det/dataset.yaml", split="test", imgsz=640, batch=16,
           workers=0, verbose=False, plots=False)
print("RESULT no-TTA mAP50", round(float(r1.box.map50), 4), flush=True)

print("--- TTA on ---", flush=True)
r2 = m.val(data="data/neu_det/dataset.yaml", split="test", imgsz=640, batch=8,
           workers=0, augment=True, verbose=False, plots=False)
print("RESULT TTA mAP50", round(float(r2.box.map50), 4), flush=True)

print("--- res 1024 ---", flush=True)
r3 = m.val(data="data/neu_det/dataset.yaml", split="test", imgsz=1024, batch=8,
           workers=0, verbose=False, plots=False)
print("RESULT 1024 mAP50", round(float(r3.box.map50), 4), flush=True)

print("--- res 1280 ---", flush=True)
r4 = m.val(data="data/neu_det/dataset.yaml", split="test", imgsz=1280, batch=4,
           workers=0, verbose=False, plots=False)
print("RESULT 1280 mAP50", round(float(r4.box.map50), 4), flush=True)
print("PROBE_DONE", flush=True)
