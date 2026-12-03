"""多模型 WBF 集成 + 官方口径 mAP 评测。

关键修正（对齐 ultralytics val 口径）：
  1. AP 计算改用官方 `ap_per_class`（1000 点插值），不再自研 101 点插值。
  2. TP 匹配复刻官方 `match_predictions`：每个 IoU 阈值独立贪心匹配、同类才匹配。
  3. predict 参数对齐 val：conf=0.001 / iou=0.7（低阈值保召回完整性）。
  4. 单模型时不做 WBF（直接评测该模型，结果应与 `model.val` 一致，用于校准）。

用法：
  python scripts/ensemble_eval.py --models models/best_s.pt:640 models/best.pt:640 [--device cpu]
"""
from __future__ import annotations
import argparse
import glob
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

IOUV = np.linspace(0.5, 0.95, 10)


def iou_mat(gt_boxes, det_boxes):
    """返回 [n_gt, n_det] 的 IoU 矩阵（xyxy 归一化坐标）。"""
    gt = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    dt = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    if len(gt) == 0 or len(dt) == 0:
        return np.zeros((len(gt), len(dt)))
    gx1, gy1, gx2, gy2 = gt[:, 0:1], gt[:, 1:2], gt[:, 2:3], gt[:, 3:4]
    dx1, dy1, dx2, dy2 = dt[None, :, 0], dt[None, :, 1], dt[None, :, 2], dt[None, :, 3]
    ix = np.clip(np.minimum(gx2, dx2) - np.maximum(gx1, dx1), 0, None)
    iy = np.clip(np.minimum(gy2, dy2) - np.maximum(gy1, dy1), 0, None)
    inter = ix * iy
    ga = (gx2 - gx1) * (gy2 - gy1)
    da = (dx2 - dx1) * (dy2 - dy1)
    union = ga + da[0] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def wbf_fuse(boxes, scores, iou_thr=0.5):
    """Weighted Boxes Fusion：boxes 归一化 xyxy，scores 置信度。"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    clusters = []
    for i in order:
        b, s = boxes[i], scores[i]
        best, biou = -1, 0.0
        for ci, c in enumerate(clusters):
            v = iou_mat([b], [[c["wb"][k] / c["w"] for k in range(4)]])[0, 0]
            if v > biou:
                biou, best = v, ci
        if best >= 0 and biou >= iou_thr:
            c = clusters[best]
            for k in range(4):
                c["wb"][k] += b[k] * s
            c["w"] += s
            c["cnt"] += 1
            c["sacc"] += s
        else:
            clusters.append({"wb": [b[k] * s for k in range(4)], "w": s, "cnt": 1, "sacc": s})
    fboxes, fscores = [], []
    for c in clusters:
        fboxes.append([c["wb"][k] / c["w"] for k in range(4)])
        fscores.append(min(1.0, c["sacc"] / c["cnt"]))
    return fboxes, fscores


def load_gt(label_dir):
    gt = {}
    classes = set()
    for lp in glob.glob(os.path.join(label_dir, "*.txt")):
        stem = os.path.splitext(os.path.basename(lp))[0]
        boxes = {}
        with open(lp) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                c = int(float(parts[0]))
                cx, cy, w, h = map(float, parts[1:5])
                boxes.setdefault(c, []).append(
                    [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                classes.add(c)
        gt[stem] = boxes
    return gt, (max(classes) + 1 if classes else 6)


def evaluate(gt, preds, n_cls):
    """用 ultralytics 官方 ap_per_class 计算 mAP50 / mAP50-95。"""
    from ultralytics.utils.metrics import ap_per_class

    dets = []
    for stem, bycls in preds.items():
        for c, lst in bycls.items():
            for box, conf in lst:
                dets.append((stem, box, float(conf), int(c)))
    dets.sort(key=lambda x: -x[2])

    gt_by_img = {}
    for stem, bycls in gt.items():
        bs, cs = [], []
        for c, lst in bycls.items():
            bs.extend(lst)
            cs.extend([int(c)] * len(lst))
        if bs:
            gt_by_img[stem] = (bs, cs)

    correct = np.zeros((len(dets), len(IOUV)), dtype=bool)
    det_by_img = {}
    for i, d in enumerate(dets):
        det_by_img.setdefault(d[0], []).append(i)

    for stem, idxs in det_by_img.items():
        if stem not in gt_by_img:
            continue
        gb, gc = gt_by_img[stem]
        db = [dets[i][1] for i in idxs]
        dc = np.array([dets[i][3] for i in idxs])
        iou = iou_mat(gb, db)
        iou = iou * (np.asarray(gc)[:, None] == dc[None, :])
        # 精确复刻 ultralytics DetectionValidator.match_predictions（非 scipy 分支）：
        # 逐检测框（按置信度降序）、逐 IoU 阈值独立贪心，动态维护 matched。
        matched = np.zeros((iou.shape[0], len(IOUV)), dtype=bool)
        thr_idx = np.arange(len(IOUV))
        for j in np.flatnonzero((iou >= IOUV.min()).any(0)):
            available = np.where(matched, 0, iou[:, j, None])
            k = available.argmax(0)
            tp_mask = available[k, thr_idx] >= IOUV
            correct[idxs[j], :] = tp_mask
            matched[k, thr_idx] |= tp_mask

    confs = np.array([d[2] for d in dets])
    pred_cls = np.array([d[3] for d in dets])
    target_cls = (np.concatenate([np.asarray(v[1]) for v in gt_by_img.values()])
                  if gt_by_img else np.array([], dtype=int))

    if len(dets) == 0:
        return 0.0, 0.0, None

    res = ap_per_class(
        correct, confs, pred_cls, target_cls,
        names={i: f"c{i}" for i in range(n_cls)})
    ap, ap_class = res[5], res[6]
    return float(ap[:, 0].mean()), float(ap.mean()), ap_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="权重路径:imgsz")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--device", default=None, help="cpu 可在训练占卡时并行跑")
    ap.add_argument("--conf", type=float, default=0.001, help="与 val 对齐用 0.001")
    ap.add_argument("--nms-iou", type=float, default=0.7, help="与 val 对齐用 0.7")
    ap.add_argument("--wbf-iou", type=float, default=0.55)
    args = ap.parse_args()

    from ultralytics import YOLO

    test_img = os.path.join(ROOT, "data", "neu_det", "test", "images")
    test_lbl = os.path.join(ROOT, "data", "neu_det", "test", "labels")
    img_files = sorted(glob.glob(os.path.join(test_img, "*")))
    gt, n_cls = load_gt(test_lbl)

    specs = []
    for m in args.models:
        w, sz = m.rsplit(":", 1)
        specs.append((YOLO(w), int(sz), w))
        print(f"[ens] 载入 {w} @ {sz}{' +TTA' if args.tta else ''}")

    raw = {os.path.splitext(os.path.basename(f))[0]: {} for f in img_files}
    for model, sz, w in specs:
        for f in img_files:
            stem = os.path.splitext(os.path.basename(f))[0]
            im = Image.open(f)
            W, H = im.size
            res = model.predict(f, imgsz=sz, conf=args.conf, iou=args.nms_iou,
                                augment=args.tta, verbose=False, device=args.device)
            for b in res[0].boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                raw[stem].setdefault(int(b.cls[0]), []).append(
                    ([x1 / W, y1 / H, x2 / W, y2 / H], float(b.conf[0])))

    preds = {}
    single = len(specs) == 1
    for stem, bycls in raw.items():
        preds[stem] = {}
        for c, lst in bycls.items():
            if single:
                preds[stem][c] = lst          # 单模型：不融合，用于对齐官方口径
            else:
                boxes = [b for b, _ in lst]
                scores = [s for _, s in lst]
                fb, fs = wbf_fuse(boxes, scores, iou_thr=args.wbf_iou)
                preds[stem][c] = list(zip(fb, fs))

    map50, map5095, _ = evaluate(gt, preds, n_cls)
    print(f"[ens] 模型数={len(specs)} mAP50={map50:.4f} mAP50-95={map5095:.4f} "
          f"tta={args.tta} conf={args.conf} nms={args.nms_iou} wbf_iou={args.wbf_iou}")


if __name__ == "__main__":
    main()
