"""传统算子对照实现（F-07）：纯 OpenCV 基线，作为深度学习方案的可解释对照与应急兜底。

处理链：灰度 → CLAHE → 顶帽变换（提暗缺陷）→ Otsu 自适应阈值 → 连通域分析 →
        面积 / 长宽比筛选 → 输出框。

注意：传统方法不分类（输出 cls="unknown"），只负责「有没有缺陷」的粗定位，
用于评审/面试对照与「训练集未覆盖新缺陷」时的兜底。
"""
from __future__ import annotations

import cv2
import numpy as np


def traditional_detect(image: np.ndarray, min_area: int = 30,
                       kernel_size: int = 15) -> dict:
    """返回与判定链兼容的缺陷列表（cls=unknown, conf=1.0）。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 顶帽：原图 - 开运算，提取比背景亮的暗缺陷区域
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel)

    _, mask = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area:
            continue
        ar = max(w, h) / max(min(w, h), 1)
        defects.append({
            "cls": "unknown",
            "cls_code": "",
            "conf": 1.0,
            "bbox": [round(float(v), 2) for v in (x, y, x + w, y + h)],
            "area_px": round(float(area), 1),
            "aspect_ratio": round(float(ar), 2),
        })

    verdict = "NG" if defects else "OK"
    return {"verdict": verdict, "defects": defects, "method": "traditional_opencv"}
