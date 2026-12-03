"""小目标切片推理（F-09）：大幅面图像切块推理再合并，提升小缺陷召回。

参数对齐 PRD 4.9：切片 640×640，重叠率 20%，合并 NMS IoU 0.5。
实现自研（不依赖 SAHI 包装器），保证在方案 B/C 下亦可复用（8.3 耦合矩阵）。
"""
from __future__ import annotations

import numpy as np

from ..config import AppConfig
from .postprocess import decode_yolov8, inverse_letterbox
from .preprocess import preprocess


def slice_infer(image: np.ndarray, detector, cfg: AppConfig) -> np.ndarray:
    """在整图上滑窗切片推理，聚合所有解码框（原图坐标系）后交给判定链。

    返回 [K,6]（x1,y1,x2,y2,cls,score），与单图 decoded 格式一致，供 judge 直接消费。
    """
    slice_size = cfg.sahi.slice_size
    overlap = cfg.sahi.overlap
    h, w = image.shape[:2]

    if h <= slice_size and w <= slice_size:
        raw = detector.backend.infer(preprocess(image, cfg.preprocess)[0])
        dec = decode_yolov8(raw)
        return inverse_letterbox(dec, preprocess(image, cfg.preprocess)[1])

    step = max(1, int(slice_size * (1 - overlap)))
    xs = list(range(0, w, step))
    ys = list(range(0, h, step))
    if xs[-1] + slice_size < w:
        xs.append(w - slice_size)
    if ys[-1] + slice_size < h:
        ys.append(h - slice_size)

    decoded_all: list[np.ndarray] = []
    for y in ys:
        for x in xs:
            sub = image[y:y + slice_size, x:x + slice_size]
            if sub.size == 0:
                continue
            inp, meta = preprocess(sub, cfg.preprocess)
            raw = detector.backend.infer(inp)
            dec = decode_yolov8(raw)
            dec = inverse_letterbox(dec, meta)
            dec[:, [0, 2]] += x
            dec[:, [1, 3]] += y
            if dec.shape[0]:
                decoded_all.append(dec)

    if not decoded_all:
        return np.zeros((0, 6), dtype=np.float32)
    merged = np.concatenate(decoded_all, axis=0)
    # 切片间重叠框用全局 NMS 合并（IoU 0.5）
    from .postprocess import nms
    keep = nms(merged, cfg.sahi.merge_iou)
    return merged[keep]
