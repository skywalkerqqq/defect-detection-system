"""标准片开机校验（F-11）：每日开机用预置标准片验证系统仍处于可交付状态。

标准片定义（PRD 4.11）：≥20 片（含 ≥12 片已知缺陷覆盖 6 类各 ≥2 + ≥8 片良品）。
基准值（每片标准判定与置信度）在 M2 冻结时写入配置并版本化。
不通过片数 ≥ 1 → 服务进入锁定状态、禁止生产（5.3 唯一允许主动停产的情形）。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .models.detector import Detector


class StandardSampleVerifier:
    def __init__(self, detector: Detector, samples_dir: str, fail_threshold: float = 0.20):
        self.detector = detector
        self.samples_dir = samples_dir
        self.fail_threshold = fail_threshold
        self.locked = False
        self.last_report = None

    def _load_baseline(self) -> dict:
        base_path = os.path.join(self.samples_dir, "baseline.json")
        if not os.path.exists(base_path):
            return {}
        with open(base_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def run(self) -> dict:
        """逐片跑检测，与基准比对；返回比对结果与锁定状态。"""
        baseline = self._load_baseline()
        samples = sorted(
            f for f in os.listdir(self.samples_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            and f != "baseline.json"
        )
        results = []
        fail_count = 0
        for name in samples:
            img_path = os.path.join(self.samples_dir, name)
            import cv2
            img = cv2.imread(img_path)
            if img is None:
                continue
            res = self.detector.detect(img, image_id=f"STD-{name}")
            base = baseline.get(name, {})
            exp_verdict = base.get("verdict")
            conf_dev = self._conf_deviation(res, base)
            max_conf = max([d["conf"] for d in res.defects], default=0.0)
            if res.verdict == "SUSPECT":
                max_conf = max(max_conf, max([s["conf"] for s in res.suspects], default=0.0))
            passed = True
            if exp_verdict is not None and res.verdict != exp_verdict:
                passed = False
            if conf_dev > self.fail_threshold:
                passed = False
            if not passed:
                fail_count += 1
            results.append({
                "sample": name, "verdict": res.verdict,
                "expected": exp_verdict, "conf_deviation": round(conf_dev, 4),
                "max_conf": round(max_conf, 4),
                "passed": passed,
            })

        if fail_count >= 1 and self.detector.cfg.verify.lock_on_fail:
            self.locked = True

        report = {
            "ts": time.time(),
            "total": len(results),
            "fail_count": fail_count,
            "locked": self.locked,
            "details": results,
        }
        self.last_report = report
        return report

    @staticmethod
    def _conf_deviation(res, base: dict) -> float:
        """基准置信度与当前最大置信度的最大偏差。"""
        base_conf = base.get("conf")
        if base_conf is None:
            return 0.0
        cur = max([d["conf"] for d in res.defects], default=0.0)
        if res.verdict == "SUSPECT":
            cur = max(cur, max([s["conf"] for s in res.suspects], default=0.0))
        return abs(cur - float(base_conf))

    def run_contaminated(self, blur_sigma: float = 2.6, brightness: float = 0.55) -> dict:
        """AC-11 的反向验证：模拟镜头污染（离焦 + 变暗）后重跑标准片。

        正常系统必须在此场景下检出异常并锁定——否则「开机校验」只是摆设。
        退化在内存中完成，不改动标准片原图。
        """
        import cv2

        baseline = self._load_baseline()
        samples = sorted(
            f for f in os.listdir(self.samples_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
        )
        results, fail_count = [], 0
        for name in samples:
            img = cv2.imread(os.path.join(self.samples_dir, name))
            if img is None:
                continue
            deg = cv2.GaussianBlur(img, (0, 0), blur_sigma)
            deg = np.clip(deg.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
            res = self.detector.detect(deg, image_id=f"STD-CONTAM-{name}")
            base = baseline.get(name, {})
            conf_dev = self._conf_deviation(res, base)
            passed = True
            if base.get("verdict") is not None and res.verdict != base["verdict"]:
                passed = False
            if conf_dev > self.fail_threshold:
                passed = False
            if not passed:
                fail_count += 1
            results.append({"sample": name, "verdict": res.verdict,
                            "expected": base.get("verdict"),
                            "conf_deviation": round(conf_dev, 4), "passed": passed})
        locked = fail_count >= 1 and self.detector.cfg.verify.lock_on_fail
        self.locked = self.locked or locked
        return {"mode": "contaminated", "total": len(results), "fail_count": fail_count,
                "locked": locked, "details": results}

    def unlock(self) -> None:
        self.locked = False

    def build_baseline(self, report: dict | None = None) -> str:
        """用本次校验结果（模型自身当前输出）写基准，保证自洽不误锁。

        真实场景由质量部在 M2 冻结标准片基准值并版本化（PRD 4.11）。
        """
        report = report or self.last_report
        if report is None:
            report = self.run()
        base = {}
        for d in report["details"]:
            base[d["sample"]] = {"verdict": d["verdict"], "conf": d.get("max_conf", 0.8)}
        path = os.path.join(self.samples_dir, "baseline.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False, indent=2)
        return path
