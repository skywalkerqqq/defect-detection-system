"""对任意权重在冻结 test 集上测 mAP（支持指定 imgsz 与 TTA）。

用法：
  python scripts/eval_weights.py <weights.pt> [--imgsz 800] [--tta]
  python scripts/eval_weights.py runs/detect/runs/defect_boost/weights/best.pt --imgsz 800 --tta
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.evaluate import eval_accuracy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--tta", action="store_true", help="开启 ultralytics 内置 TTA")
    ap.add_argument("--device", default=None, help="cpu 可在训练占卡时并行跑")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    metrics = model.val(data=os.path.join(ROOT, "data", "neu_det", "dataset.yaml"),
                        split="test", imgsz=args.imgsz, batch=16, verbose=False,
                        plots=False, augment=args.tta, device=args.device,
                        project="runs", name="eval_tmp", exist_ok=True)
    names = list(metrics.names.values()) if isinstance(metrics.names, dict) else list(metrics.names)
    ap50 = [round(float(x), 4) for x in metrics.box.ap50]
    ap = [round(float(x), 4) for x in metrics.box.ap]
    print(f"[eval] weights={args.weights} imgsz={args.imgsz} tta={args.tta}")
    print(f"[eval] mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"P={metrics.box.mp:.4f} R={metrics.box.mr:.4f}")
    print("[eval] 逐类 AP50:", dict(zip(names, ap50)))
    print("[eval] 逐类 AP50-95:", dict(zip(names, ap)))


if __name__ == "__main__":
    main()
