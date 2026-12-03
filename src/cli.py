"""命令行入口：数据集准备 / 训练 / 导出 / 服务 / 演示。

用法示例：
  python -m src.cli prepare            # 生成合成数据集（默认，可靠可跑）
  python -m src.cli prepare --real     # 尝试下载真实 NEU-DET
  python -m src.cli train --epochs 30  # 从头训练 yolov8n（无需下载预训练权重）
  python -m src.cli export             # 导出 ONNX（nms=False）
  python -m src.cli demo               # 准备+训练+导出+注册+标准片基线+灌入演示数据
  python -m src.cli serve              # 启动检测服务（看板/工作台）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cmd_prepare(args):
    from .data.dataset import generate_synthetic, prepare_real
    real_root = os.path.join(ROOT, "data", "neu_det")
    if not getattr(args, "synthetic", False):
        stats = prepare_real(real_root, cache_dir=os.path.join(ROOT, "data", "_cache"))
        if stats:
            print("[prepare] 真实 NEU-DET 已就绪:",
                  json.dumps({k: v for k, v in stats.items() if k != "yaml"}))
            return
        print("[prepare] 真实数据不可达，回退合成数据")
    dest = os.path.join(ROOT, "data", "neu_synthetic")
    stats = generate_synthetic(dest, n_per_class=args.n_per_class)
    print("[prepare] 合成数据集已生成:", json.dumps({k: v for k, v in stats.items() if k != 'yaml'}))


def _train_yaml() -> str | None:
    from .data.dataset import resolve_dataset_root
    root = resolve_dataset_root()
    return os.path.join(root, "dataset.yaml") if root else None


def _cmd_train(args):
    from ultralytics import YOLO
    yaml_path = _train_yaml()
    if not yaml_path:
        print("[train] 未找到 dataset.yaml，请先运行 prepare"); sys.exit(1)
    # 优先用官方预训练权重（COCO 迁移，收敛快、精度高）；不可达则从头训练
    pretrained = "yolov8n.pt"
    try:
        import urllib.request
        urllib.request.urlopen(
            urllib.request.Request("https://github.com/ultralytics/assets/releases", method="HEAD"), timeout=8)
    except Exception:  # noqa: BLE001
        pretrained = "yolov8n.yaml"
    print(f"[train] 数据集={yaml_path} 初始化={pretrained} epochs={args.epochs}")
    model = YOLO(pretrained)
    model.train(data=yaml_path, epochs=args.epochs, imgsz=640, batch=16,
                project=os.path.join(ROOT, "runs"), name="defect", exist_ok=True, verbose=False,
                patience=30, workers=4, cache=False)
    best = os.path.join(ROOT, "runs", "defect", "weights", "best.pt")
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    import shutil
    shutil.copy(best, os.path.join(ROOT, "models", "best.pt"))
    print("[train] 完成，权重已复制到 models/best.pt")


def _cmd_export(args):
    from .quantize import export_onnx
    out = export_onnx(os.path.join(ROOT, "models", "best.pt"),
                      os.path.join(ROOT, "models", "best.onnx"))
    print(f"[export] ONNX 已导出: {out}")


def _cmd_standard(args):
    from .config import load_config
    from .models.detector import Detector
    from .verify import StandardSampleVerifier
    cfg = load_config()
    det = Detector(cfg, weights=os.path.join(ROOT, "models", "best.pt"))
    ver = StandardSampleVerifier(det, cfg.verify.standard_samples_dir, cfg.verify.fail_threshold)
    report = ver.run()
    base_path = ver.build_baseline(report)
    print(f"[standard] 校验完成 {report['total']} 片，失败 {report['fail_count']}，锁定={report['locked']}")
    print(f"[standard] 基准已写 {base_path}")
    if getattr(args, "contaminate", False):
        bad = ver.run_contaminated()
        ver.unlock()
        print(f"[standard] AC-11 镜头污染模拟：失败 {bad['fail_count']}/{bad['total']}，"
              f"触发锁定={bad['locked']}（应为 True）")


def _cmd_demo(args):
    import glob
    import shutil

    from .data.dataset import resolve_dataset_root
    cfg = load_config()
    sdest = os.path.join(ROOT, cfg.verify.standard_samples_dir)
    os.makedirs(sdest, exist_ok=True)
    _cmd_prepare(argparse.Namespace(synthetic=getattr(args, "synthetic", False),
                                    n_per_class=args.n_per_class))
    data_root = resolve_dataset_root()
    for p in glob.glob(os.path.join(data_root, "standard", "images", "*")):
        shutil.copy(p, sdest)
    _cmd_train(argparse.Namespace(epochs=args.epochs))
    _cmd_export(argparse.Namespace())
    # 注册模型版本
    from .versioning import ModelRegistry
    tag = "neu-det" if data_root.endswith("neu_det") else "synthetic"
    ver = f"v1.1.0-{tag}"
    reg = ModelRegistry(os.path.join(ROOT, "data", "models", "registry.json"))
    reg.register(ver, os.path.join(ROOT, "models", "best.pt"),
                 f"ds-train-{tag}", {"note": f"{tag} baseline", "epochs": args.epochs}, "demo")
    reg.switch(ver, by="demo")
    _cmd_standard(argparse.Namespace())
    # 灌入演示数据：测试集抽样
    from .models.detector import Detector
    from .storage import SQLiteStore
    import cv2
    det = Detector(cfg, weights=os.path.join(ROOT, "models", "best.pt"))
    store = SQLiteStore(cfg.storage.db, cfg.storage.evidence_dir)
    img_dir = os.path.join(data_root, "test", "images")
    files = sorted(glob.glob(os.path.join(img_dir, "*")))[:120]
    for p in files:
        img = cv2.imread(p)
        if img is None:
            continue
        res = det.detect(img, image_id=os.path.splitext(os.path.basename(p))[0])
        store.insert(res, image=img, mm_per_px=cfg.calib.get("mm_per_px"),
                     ok_sample_rate=cfg.judge.trace_ok_sample_rate)
    print(f"[demo] 完成（数据集={data_root}）：权重/ONNX/版本 {ver}/标准片基准/演示数据均已就绪。"
          "运行 `python -m src.cli serve` 启动服务。")


def _cmd_eval(args):
    from .config import load_config
    from .data.dataset import resolve_dataset_root
    from .evaluate import run_all
    cfg = load_config()
    root = resolve_dataset_root()
    if not root:
        print("[eval] 未找到数据集，请先 prepare"); sys.exit(1)
    weights = os.path.join(ROOT, "models", "best.pt")
    if not os.path.exists(weights):
        print("[eval] 未找到 models/best.pt，请先 train"); sys.exit(1)
    rep = run_all(cfg, weights, os.path.join(root, "dataset.yaml"), root,
                  skip_consistency=args.skip_consistency, consistency_n=args.n)
    a = rep["accuracy"]
    print(f"[eval] mAP50={a['mAP50']} mAP50-95={a['mAP50_95']} P={a['precision']} R={a['recall']}")
    c = rep.get("consistency") or {}
    if "max_box_dev_px" in c:
        print(f"[eval] 一致性：框偏差 {c['max_box_dev_px']}px，置信度偏差 {c['max_conf_dev']}")
    print("[eval] 明细见 data/eval/summary.md")


def _cmd_seed(args):
    """灌入演示数据：用当前权重跑测试集若干张，写入存储与证据图（看板/工作台先用得上）。"""
    import glob
    import random

    import cv2

    from .config import load_config
    from .data.dataset import resolve_dataset_root
    from .models.detector import Detector
    from .storage import SQLiteStore

    cfg = load_config()
    root = resolve_dataset_root()
    from .versioning import ModelRegistry
    reg = ModelRegistry(os.path.join(ROOT, "data", "models", "registry.json"))
    active = reg.get_active()
    weights = reg.get_weights(active) if active else os.path.join(ROOT, "models", "best.pt")
    det = Detector(cfg, weights=weights, model_version=active)
    store = SQLiteStore(cfg.storage.db, cfg.storage.evidence_dir, cfg.storage.retain_ok_days)
    files = sorted(glob.glob(os.path.join(root, "test", "images", "*")))
    random.Random(0).shuffle(files)
    files = files[:args.n]
    stations = ["ST-01", "ST-02"]
    counts = {"OK": 0, "NG": 0, "SUSPECT": 0}
    for i, p in enumerate(files):
        img = cv2.imread(p)
        if img is None:
            continue
        img_id = os.path.splitext(os.path.basename(p))[0]
        res = det.detect(img, image_id=img_id,
                         overrides={"station": stations[i % 2], "batch": "B20261022"})
        store.insert(res, image=img, station=stations[i % 2], batch="B20261022",
                     mm_per_px=cfg.calib.get("mm_per_px"),
                     ok_sample_rate=cfg.judge.trace_ok_sample_rate)
        counts[res.verdict] = counts.get(res.verdict, 0) + 1
    print(f"[seed] 已写入 {sum(counts.values())} 条：{json.dumps(counts, ensure_ascii=False)}")


def _cmd_serve(args):
    import uvicorn
    os.chdir(ROOT)
    uvicorn.run("src.service:app", host=args.host, port=args.port, log_level="info")


def main():
    ap = argparse.ArgumentParser(description="工业缺陷检测视觉系统 CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--real", action="store_true"); p.add_argument("--synthetic", action="store_true"); p.add_argument("--n_per_class", type=int, default=300); p.set_defaults(func=_cmd_prepare)
    t = sub.add_parser("train"); t.add_argument("--epochs", type=int, default=30); t.set_defaults(func=_cmd_train)
    e = sub.add_parser("export"); e.set_defaults(func=_cmd_export)
    s = sub.add_parser("standard"); s.add_argument("--contaminate", action="store_true"); s.set_defaults(func=_cmd_standard)
    ev = sub.add_parser("eval"); ev.add_argument("--skip-consistency", action="store_true"); ev.add_argument("--n", type=int, default=200); ev.set_defaults(func=_cmd_eval)
    d = sub.add_parser("demo"); d.add_argument("--epochs", type=int, default=30); d.add_argument("--n_per_class", type=int, default=300); d.add_argument("--synthetic", action="store_true"); d.set_defaults(func=_cmd_demo)
    sv = sub.add_parser("serve"); sv.add_argument("--host", default="0.0.0.0"); sv.add_argument("--port", type=int, default=8000); sv.set_defaults(func=_cmd_serve)
    sd = sub.add_parser("seed"); sd.add_argument("--n", type=int, default=120); sd.set_defaults(func=_cmd_seed)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
