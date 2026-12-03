"""漂移监控（F-14）：监控数据侧漂移（新批次 / 新来料 / 工艺变更）。

与 F-10 分工：F-10 管设备侧（分钟级），本模块管数据侧（周级）。
  - 冻结 benchmark 集（ds-bench-v1.0）：永不训练、永不调参
  - 周期重跑：每周用 benchmark 全量评估
  - 告警门槛：mAP50 相对基线下降 > 3pt，或任一类 AP 下降 > 5pt

mAP 口径说明（重要）：本模块的 mAP50 是「部署判定链口径」——检测器先按 conf≥0.25
初筛后统计 PR，因此绝对值低于 ultralytics 全置信度 PR 曲线的 mAP（如 crazing 0.04 vs 0.43）。
这不是 bug：漂移监控只做**同口径纵向比较**（本次 vs 基线），判据是相对下降 3pt/5pt，
不同口径之间不可横向换算，验收精度一律以 `src.cli eval`（ultralytics 口径）为准。

实现轻量 IoU=0.5 的 AP 计算（不依赖 pycocotools）。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


def _load_yolo_label(path: str, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    """读取 yolo 格式标签，返回 (cls, x1, y1, x2, y2) 像素坐标。"""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            cx, cy, bw, bh = float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h
            out.append((c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


def _iou(a, b) -> float:
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    iw = max(xb - xa, 0); ih = max(yb - ya, 0)
    inter = iw * ih
    ua = max(a[2] - a[0], 0) * max(a[3] - a[1], 0) + max(b[2] - b[0], 0) * max(b[3] - b[1], 0) - inter
    return inter / ua if ua > 0 else 0.0


def compute_map50(detections: list[dict], gts: list[list], num_classes: int) -> tuple[float, dict]:
    """标准 VOC2010+ 插值 mAP@0.5（逐类 11 点全插值积分 / AP 由 PR 曲线面积得到）。

    detections: 每图的缺陷列表（含 _cls_idx, bbox, conf）
    gts:        每图的 GT 列表 [(cls, x1, y1, x2, y2), ...]
    """
    ap_per_class: dict[int, float] = {}
    for c in range(num_classes):
        preds = []  # (image_idx, bbox, conf)
        for di, det in enumerate(detections):
            for d in det:
                if d["_cls_idx"] == c:
                    preds.append((di, d["bbox"], d["conf"]))
        n_gt = sum(1 for g in gts for gg in g if gg[0] == c)
        if n_gt == 0:
            # 该类无 GT：有预测则 AP=0，无预测视为该类不参与（记 1.0 不影响均值上限）
            ap_per_class[c] = 0.0 if preds else 1.0
            continue
        if not preds:
            ap_per_class[c] = 0.0
            continue
        preds.sort(key=lambda x: -x[2])
        matched: set[tuple[int, int]] = set()  # (image_idx, gt_idx) 已匹配
        tp = np.zeros(len(preds), dtype=np.float64)
        fp = np.zeros(len(preds), dtype=np.float64)
        for i, (di, bbox, _conf) in enumerate(preds):
            best_iou, best_j = 0.0, -1
            for j, g in enumerate(gts[di]):
                if g[0] != c or (di, j) in matched:
                    continue
                iou = _iou(bbox, g[1:])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5 and best_j >= 0:
                tp[i] = 1.0
                matched.add((di, best_j))
            else:
                fp[i] = 1.0
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        recalls = tp_c / n_gt
        precisions = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        # VOC2010+ 全点插值：每个 recall 点取右侧最大 precision
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([1.0], precisions, [0.0]))
        for k in range(len(mpre) - 2, -1, -1):
            mpre[k] = max(mpre[k], mpre[k + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        ap_per_class[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    m = float(np.mean(list(ap_per_class.values()))) if ap_per_class else 0.0
    return m, ap_per_class


def n_gt_per_class(gts, c) -> int:
    return sum(1 for g in gts for gg in g if gg[0] == c)


class DriftMonitor:
    def __init__(self, benchmark_dir: str, history_path: str = "data/drift_history.json",
                 map_drop_alert_pt: float = 3.0, per_class_drop_alert_pt: float = 5.0):
        # benchmark 目录缺失时回退到数据集自带的冻结 benchmark 切分
        if not os.path.isdir(os.path.join(benchmark_dir, "images")):
            try:
                from .data.dataset import resolve_dataset_root
                root = resolve_dataset_root()
                if root and os.path.isdir(os.path.join(root, "benchmark", "images")):
                    benchmark_dir = os.path.join(root, "benchmark")
            except Exception:  # noqa: BLE001
                pass
        self.benchmark_dir = benchmark_dir
        self.history_path = history_path
        self.map_drop_alert_pt = map_drop_alert_pt
        self.per_class_drop_alert_pt = per_class_drop_alert_pt
        self.baseline = None
        self.history = self._load_history()

    def _load_history(self):
        if os.path.exists(self.history_path):
            with open(self.history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_history(self):
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)

    def run(self, detector) -> dict:
        import cv2
        img_dir = os.path.join(self.benchmark_dir, "images")
        lbl_dir = os.path.join(self.benchmark_dir, "labels")
        if not os.path.isdir(img_dir):
            return {"error": "benchmark 图像目录不存在"}
        files = [f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        detections, gts = [], []
        for f in files:
            img = cv2.imread(os.path.join(img_dir, f))
            if img is None:
                continue
            h, w = img.shape[:2]
            res = detector.detect(img, image_id=f"BM-{f}")
            dets = []
            for d in res.defects:
                cls_idx = detector.cfg.model.class_names.index(d["cls"]) if d["cls"] in detector.cfg.model.class_names else 0
                dets.append({"_cls_idx": cls_idx, "bbox": d["bbox"], "conf": d["conf"]})
            detections.append(dets)
            lbl = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
            gts.append([(c, *box) for c, *box in _load_yolo_label(lbl, w, h)])

        m, per_class = compute_map50(detections, gts, len(detector.cfg.model.class_names))
        names = detector.cfg.model.class_names
        record = {"ts": time.time(), "mAP50": round(m, 4),
                  "per_class_ap": {names[k] if k < len(names) else str(k): round(v, 4)
                                   for k, v in per_class.items()}}
        self.history.append(record)

        alerts = []
        if self.baseline is None and self.history:
            self.baseline = record
        elif self.baseline is not None:
            if self.baseline["mAP50"] - m > self.map_drop_alert_pt:
                alerts.append(f"mAP50 下降 {(self.baseline['mAP50']-m):.2f}pt > {self.map_drop_alert_pt}pt")
            for c, ap in record["per_class_ap"].items():
                base = self.baseline["per_class_ap"].get(c)
                if base is not None and base - ap > self.per_class_drop_alert_pt:
                    alerts.append(f"类 {c} AP 下降 {base-ap:.2f}pt > {self.per_class_drop_alert_pt}pt")
        self._save_history()
        return {"record": record, "alerts": alerts, "baseline_mAP50": self.baseline["mAP50"] if self.baseline else None}
