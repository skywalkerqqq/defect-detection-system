"""系统自检与告警（F-10）：监控设备侧漂移（光照、镜头、对焦）。

维度（PRD 4.10）：
  - 图像质量：平均梯度、拉普拉斯方差低于基线 30% 告警
  - 判定分布：连续 N 件置信度中位数低于基线 40% 告警
  - 亮度/色温漂移：ROI 平均灰度偏离基线 ±15% 告警（V1.1 新增）
  - 服务健康：推理耗时 P99、错误码计数（由服务层补充）

注：本模块管「设备侧」漂移（分钟级），数据侧漂移由 drift.py 承担（周级）。
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import SelfCheckConfig


class SelfChecker:
    def __init__(self, cfg: SelfCheckConfig):
        self.cfg = cfg
        self.baseline = None          # dict: grad, lap_var, brightness
        self._conf_window: list[float] = []
        self._conf_baseline = None
        self.alerts: list[dict] = []

    def calibrate(self, images: list[np.ndarray]) -> dict:
        metrics = [self._metrics(im) for im in images if im is not None]
        if not metrics:
            return {}
        grad = np.median([m["grad"] for m in metrics])
        lap = np.median([m["lap_var"] for m in metrics])
        bri = np.median([m["brightness"] for m in metrics])
        self.baseline = {"grad": grad, "lap_var": lap, "brightness": bri}
        return dict(self.baseline)

    @staticmethod
    def _metrics(image: np.ndarray) -> dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = gray.astype(np.uint8)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = float(np.mean(np.sqrt(gx ** 2 + gy ** 2)))
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # ROI 中心区域亮度（假设工件居中）
        h, w = gray.shape
        roi = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        bri = float(np.mean(roi))
        return {"grad": grad, "lap_var": lap, "brightness": bri}

    def update(self, image: np.ndarray, result) -> list[dict]:
        """处理一帧，返回本次新增告警列表。"""
        if self.baseline is None:
            self.calibrate([image])
        m = self._metrics(image)
        alerts = []

        if m["grad"] < self.baseline["grad"] * (1 - self.cfg.gradient_drop_ratio):
            alerts.append(self._alert("gradient_drop",
                           f"平均梯度 {m['grad']:.1f} < 基线 {self.baseline['grad']:.1f}"))
        if m["lap_var"] < self.baseline["lap_var"] * (1 - self.cfg.laplacian_drop_ratio):
            alerts.append(self._alert("sharpness_drop",
                           f"拉普拉斯方差 {m['lap_var']:.1f} < 基线 {self.baseline['lap_var']:.1f}"))
        if abs(m["brightness"] - self.baseline["brightness"]) > self.baseline["brightness"] * self.cfg.brightness_drift_ratio:
            alerts.append(self._alert("brightness_drift",
                           f"ROI 亮度 {m['brightness']:.1f} 偏离基线 {self.baseline['brightness']:.1f}"))

        # 置信度中位数窗口
        max_conf = max([d["conf"] for d in result.defects], default=0.0)
        if result.verdict == "SUSPECT":
            max_conf = max(max_conf, max([s["conf"] for s in result.suspects], default=0.0))
        self._conf_window.append(max_conf)
        if len(self._conf_window) > self.cfg.conf_median_window:
            self._conf_window.pop(0)
        if len(self._conf_window) == self.cfg.conf_median_window:
            med = float(np.median(self._conf_window))
            if self._conf_baseline is None:
                self._conf_baseline = med
            elif med < self._conf_baseline * (1 - self.cfg.conf_median_drop_ratio):
                alerts.append(self._alert("confidence_drop",
                               f"连续 {self.cfg.conf_median_window} 件置信度中位数 {med:.3f} < 基线 {self._conf_baseline:.3f}"))
        self.alerts.extend(alerts)
        return alerts

    @staticmethod
    def _alert(kind: str, msg: str) -> dict:
        import time
        return {"kind": kind, "msg": msg, "ts": time.time()}
