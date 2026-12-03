"""图像预处理（F-02）。

严格约束：训练与推理两侧共用同一份预处理实现（PRD「前后处理自研、禁止各写一套」）。
流水线：畸变校正（可选）→ letterbox → 归一化(/255) → CLAHE 增强（灰度通道）。

letterbox + 归一化的数值必须和训练时一致，否则精度断崖（PRD 6.3 决策表）。
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import PreprocessConfig


def to_rgb(img: np.ndarray) -> np.ndarray:
    """任意输入转 RGB uint8。支持灰度 / BGR / RGBA。"""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    if img.ndim == 3 and img.shape[2] == 3:
        # 假定 OpenCV 读入为 BGR
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise ValueError(f"不支持的图像维度: {img.shape}")


def letterbox(img: np.ndarray, target: int, pad_value: int = 114):
    """保持宽高比的 letterbox 缩放。

    返回 (padded, scale, (dw, dh))：
      scale  : 实际缩放比（原图→640 的较小边比例）
      (dw,dh): 左右/上下填充像素（已居中）
    """
    h, w = img.shape[:2]
    r = min(target / w, target / h)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    pad_w, pad_h = target - new_w, target - new_h
    dw, dh = pad_w // 2, pad_h // 2

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = dh, pad_h - dh
    left, right = dw, pad_w - dw
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value))
    return padded, r, (dw, dh)


def apply_clahe(rgb: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """对灰度通道做 CLAHE，提升低对比度缺陷（龟裂、麻点）可见性。

    实现策略：转灰度做 CLAHE，再叠回彩色通道，保证与单通道灰度图（NEU-DET 200×200）
    和多通道图一致。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def distortion_correct(img: np.ndarray, mapx: np.ndarray, mapy: np.ndarray) -> np.ndarray:
    """相机畸变校正（5.2）。在校正后的图像上再做 letterbox（顺序不可颠倒）。"""
    return cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)


def preprocess(
    image: np.ndarray,
    cfg: PreprocessConfig,
    calib_map: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """端到端预处理，返回 (input_tensor [1,3,H,W] float32 in [0,1], meta)。

    meta 含 scale / pad / orig_size，供后处理坐标反算使用。
    """
    rgb = to_rgb(image).astype(np.uint8)

    if cfg.distortion_correction and calib_map is not None:
        rgb = distortion_correct(rgb, calib_map[0], calib_map[1])

    rgb = apply_clahe(rgb, cfg.clahe_clip, cfg.clahe_tile)
    padded, scale, (dw, dh) = letterbox(rgb, cfg.input_size, cfg.pad_value)

    # 归一化：/255（mean=0,std=1，与训练严格一致）
    arr = padded.astype(np.float32) / 255.0
    mean = np.asarray(cfg.normalize_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg.normalize_std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)[None, ...]  # [1,3,H,W]

    meta = {
        "scale": scale,
        "pad": (dw, dh),
        "orig_w": image.shape[1],
        "orig_h": image.shape[0],
        "input_size": cfg.input_size,
    }
    return arr, meta
