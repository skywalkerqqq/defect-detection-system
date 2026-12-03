"""诊断：提取官方 DetectionValidator 的 stats，验证 ap_per_class 用法是否对齐。

目的：定位自定义评测 ensemble_eval.py 比官方 val 低 4.2pt 的原因。
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.utils.metrics import ap_per_class

    args = get_cfg(overrides=dict(
        model=os.path.join(ROOT, "models/best.pt"),
        data=os.path.join(ROOT, "data/neu_det/dataset.yaml"),
        split="test", imgsz=640, conf=0.001, iou=0.7,
        device=0, plots=False, verbose=False, workers=0,
    ))
    v = DetectionValidator(args=args)
    v(model=None)
    print("stats 组数:", len(v.stats))
    s0 = v.stats[0]
    print("首组元素数:", len(s0), " 形状:", [np.asarray(x).shape for x in s0])

    tp = np.concatenate([x[0] for x in v.stats], 0)
    conf = np.concatenate([x[1] for x in v.stats], 0)
    pc = np.concatenate([x[2] for x in v.stats], 0)
    tc = np.concatenate([x[3] for x in v.stats], 0)
    print("总 det:", tp.shape, " GT:", tc.shape)

    res = ap_per_class(tp, conf, pc, tc, names={i: str(i) for i in range(6)})
    ap = res[5]
    print("用官方 stats + ap_per_class 复算: mAP50=%.4f mAP50-95=%.4f"
          % (ap[:, 0].mean(), ap.mean()))


if __name__ == "__main__":
    main()
