"""yolov8m 冲 0.85 强化训练（F-03 链路不变）。

策略（针对 NEU-DET 200x200 小缺陷 + crazing 难类）：
  - 数据：原 train(1242)+val(264) 合并，留出 150 张作早停 val，test(240) 冻结不动 -> 训练 ~1356 张。
  - 分辨率：imgsz=800（小目标友好，相对 640 提升缺陷像素占比）。
  - 增强：mosaic + mixup + random-erasing(cutout) + 强几何/色彩抖动 + focal loss(fl_gamma) 针对难类。
  - 调度：AdamW, lr0=0.001, cos_lr, epochs=200, patience=60, cache=ram 提速。
  - 不改动 models/best.pt（当前激活 v1.3.0 m），权重落 runs/detect/runs/defect_boost，收尾时再决定是否注册。
"""
from __future__ import annotations
import os
import random

import yaml
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "neu_det")

# ── 1. 构造最大化训练切分 ──────────────────────────────
train_imgs = sorted(os.path.join(DATA, "train", "images", f)
                    for f in os.listdir(os.path.join(DATA, "train", "images")))
val_imgs = sorted(os.path.join(DATA, "val", "images", f)
                  for f in os.listdir(os.path.join(DATA, "val", "images")))

rng = random.Random(0)
rng.shuffle(train_imgs)
holdout = train_imgs[:150]          # 早停 val
train_set = train_imgs[150:] + val_imgs   # 合并训练（含原 val）

os.makedirs(os.path.join(DATA, "splits_boost"), exist_ok=True)
with open(os.path.join(DATA, "splits_boost", "train.txt"), "w") as f:
    f.write("\n".join(train_set) + "\n")
with open(os.path.join(DATA, "splits_boost", "val.txt"), "w") as f:
    f.write("\n".join(holdout) + "\n")

boost_yaml = os.path.join(DATA, "dataset_boost.yaml")
with open(boost_yaml, "w") as f:
    yaml.safe_dump({
        "path": DATA,
        "train": "splits_boost/train.txt",
        "val": "splits_boost/val.txt",
        "test": "test/images",
        "nc": 6,
        "names": ["crazing", "inclusion", "patches", "pitted_surface",
                  "rolled-in_scale", "scratches"],
    }, f, allow_unicode=True)
print(f"[boost] train={len(train_set)} val={len(holdout)} (test 冻结 240)")

# ── 2. 强化训练 ──────────────────────────────────────
m = YOLO(os.path.join(ROOT, "yolov8m.pt"))
m.train(
    data=boost_yaml,
    epochs=200, imgsz=800, batch=6,
    project=os.path.join(ROOT, "runs"), name="defect_boost", exist_ok=True,
    patience=60, workers=0, cache="ram", seed=0, device=0,
    optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, warmup_epochs=3,
    mosaic=1.0, close_mosaic=20,
    mixup=0.15, erasing=0.15,
    scale=0.6, translate=0.15, fliplr=0.5, flipud=0.2,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.5,
    degrees=5.0, perspective=0.0005, shear=1.0,
    box=7.5, cls=1.0, dfl=1.5,
    amp=True,
)
print("TRAIN_BOOST_DONE")
