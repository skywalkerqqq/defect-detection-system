"""后处理（F-01/F-04）：解码 YOLOv8 原始输出、NMS（部署侧）、坐标反算。

设计要点（PRD 4.4 / 6.3）：NMS 留在部署侧、前后处理自研，保证三后端（PyTorch /
ONNX Runtime / TensorRT）输出格式完全同构，可逐层对齐验证。

原始输出约定（ultralytics 导出 nms=False）：shape = [1, 4 + nc, N]
  - 前 4 行：(cx, cy, w, h)，单位 = 模型输入像素（640 坐标系）
  - 后 nc 行：类别 logits（未过 sigmoid）
"""
from __future__ import annotations

import numpy as np

# 一次性加载 torchvision 的 NMS（首次 import 有 ~3s 开销，不能放在热路径里惰性调用）
try:  # pragma: no cover - 依赖可选
    import torch as _torch
    from torchvision.ops import nms as _tv_nms
    _HAS_TV_NMS = True
except Exception:  # noqa: BLE001
    _torch = None
    _tv_nms = None
    _HAS_TV_NMS = False


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def decode_yolov8(raw: np.ndarray, conf_floor: float = 1e-3) -> np.ndarray:
    """把 raw 张量解码为 [K, 6] = [x1, y1, x2, y2, cls, score]（640 输入坐标系）。

    conf_floor 仅用于粗筛，真正的候选阈值(0.25)在判定链步骤②执行。

    注意：ultralytics 的 Detect 头（以及它导出的 ONNX）输出的类别通道**已经是 sigmoid 后的
    概率**。V1.0 在这里又套了一次 sigmoid，把 0.9 压成 0.71、把 0.02 压成 0.505，导致
    「所有 anchor 都像 0.5，8000+ 候选全过 0.25」的假象。这里按取值范围自适应：
    落在一小段 [0,1] 内视为概率，明显越界才按 logits 处理。
    """
    if raw.ndim == 3:
        raw = raw[0]
    coords = raw[:4, :]              # (4, N)
    logits = raw[4:, :]              # (nc, N)
    if logits.size and (float(logits.max()) > 1.0 or float(logits.min()) < 0.0):
        scores = _sigmoid(logits)     # 真·logits（部分自训练导出）
    else:
        scores = logits               # 已过 sigmoid（ultralytics 默认）

    nc, n = scores.shape
    best_cls = np.argmax(scores, axis=0)      # (N,)
    best_score = scores[best_cls, np.arange(n)]  # (N,)

    mask = best_score > conf_floor
    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32)
    coords = coords[:, mask]
    best_cls = best_cls[mask]
    best_score = best_score[mask]

    cx, cy, w, h = coords[0], coords[1], coords[2], coords[3]
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0

    out = np.stack([x1, y1, x2, y2, best_cls.astype(np.float32), best_score], axis=1)
    return out.astype(np.float32)


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """box: [x1,y1,x2,y2]; boxes: [M,4] → 返回 [M] IoU。"""
    xa = np.maximum(box[0], boxes[:, 0])
    ya = np.maximum(box[1], boxes[:, 1])
    xb = np.minimum(box[2], boxes[:, 2])
    yb = np.minimum(box[3], boxes[:, 3])
    iw = np.clip(xb - xa, 0, None)
    ih = np.clip(yb - ya, 0, None)
    inter = iw * ih
    area_box = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / np.clip(union, 1e-9, None), 0.0)


def nms(boxes: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    """按类别做标准 IoU NMS，返回保留的行索引（对齐 PRD 步骤③）。

    优先走 torchvision 的 C++ 实现（600 框从 ~250ms 降到 ~1ms）；无 torch 时用
    逐类向量化回退。两类之间不互相抑制——用「类别偏移」把不同类放到互不重叠的坐标空间。
    """
    if boxes.shape[0] == 0:
        return []
    if not _HAS_TV_NMS:
        return _nms_numpy(boxes, iou_thr)
    b = _torch.from_numpy(np.ascontiguousarray(boxes[:, :4], dtype=np.float32))
    s = _torch.from_numpy(np.ascontiguousarray(boxes[:, 5], dtype=np.float32))
    cls = _torch.from_numpy(np.ascontiguousarray(boxes[:, 4], dtype=np.float32))
    off = (cls[:, None] * 1e4).expand(-1, 4)      # 类别偏移：跨类不互相抑制
    keep = _tv_nms(b + off, s, float(iou_thr))
    return [int(i) for i in keep.tolist()]


def _nms_numpy(boxes: np.ndarray, iou_thr: float) -> list[int]:
    """纯 numpy 回退：逐类贪心抑制。"""
    keep: list[int] = []
    for c in np.unique(boxes[:, 4]):
        idxs = np.where(boxes[:, 4] == c)[0]
        order = idxs[np.argsort(-boxes[idxs, 5])]
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            rest = order[1:]
            iou_vals = iou(boxes[i, :4], boxes[rest, :4])
            order = rest[~(iou_vals > iou_thr)]
    return sorted(keep)


def inverse_letterbox(boxes: np.ndarray, meta: dict) -> np.ndarray:
    """把 640 输入坐标系的框反算回原图坐标系，并裁剪到图像范围内。

    boxes: [K,6] = [x1,y1,x2,y2,cls,score]
    """
    if boxes.shape[0] == 0:
        return boxes
    scale = meta["scale"]
    dw, dh = meta["pad"]
    out = boxes.copy()
    out[:, 0] = (boxes[:, 0] - dw) / scale
    out[:, 1] = (boxes[:, 1] - dh) / scale
    out[:, 2] = (boxes[:, 2] - dw) / scale
    out[:, 3] = (boxes[:, 3] - dh) / scale
    out[:, 0] = np.clip(out[:, 0], 0, meta["orig_w"])
    out[:, 1] = np.clip(out[:, 1], 0, meta["orig_h"])
    out[:, 2] = np.clip(out[:, 2], 0, meta["orig_w"])
    out[:, 3] = np.clip(out[:, 3], 0, meta["orig_h"])
    return out


def area_of(boxes: np.ndarray) -> np.ndarray:
    """boxes: [K,6] → [K] 面积（像素）。"""
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return w * h
