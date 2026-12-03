"""配置加载：把 config/default.yaml 映射为可点访问的对象，并支持环境变量覆盖。

对齐 PRD V1.1 附录 C：所有阈值外置，现场调整无需重新发版。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class ModelConfig:
    class_names: list[str] = field(default_factory=list)
    class_codes: list[str] = field(default_factory=list)
    input_size: int = 640
    conf_threshold: float = 0.25
    judge_threshold: float = 0.45
    nms_iou: float = 0.45
    weights: str = "models/best.pt"


@dataclass
class JudgeConfig:
    min_area: int = 30
    merge_iou: float = 0.3
    cls_thresholds: dict[str, float] = field(default_factory=dict)
    trace_ok_sample_rate: float = 0.01
    # 疑似抽检带宽：只有落在 [cls_threshold*(1-ratio), cls_threshold) 的框才进复核队列。
    # 若把 conf~judge 全区间都算疑似（0.25–0.45），一张图会产出数百个疑似框，
    # 复核队列被噪声淹没、OK 率被拖到接近 0，产线无法使用。带宽可配，默认 25%。
    suspect_band_ratio: float = 0.25
    # 单图疑似框上限：按置信度取 Top-K，防止非稳态模型（或镜头污染）把队列灌爆
    max_suspects: int = 20


@dataclass
class RuntimeConfig:
    backend: str = "onnxruntime"
    precision: str = "fp16"
    max_batch: int = 1
    device: str = "cuda:0"
    detect_timeout_ms: int = 200


@dataclass
class PreprocessConfig:
    input_size: int = 640
    pad_value: int = 114
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    distortion_correction: bool = False
    normalize_mean: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    normalize_std: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


@dataclass
class SlicingConfig:
    enabled: bool = False
    overlap: float = 0.2
    slice_size: int = 640
    merge_iou: float = 0.5


@dataclass
class VerifyConfig:
    standard_samples_dir: str = "data/standard_samples"
    lock_on_fail: bool = True
    fail_threshold: float = 0.20


@dataclass
class StorageConfig:
    db: str = "data/inspection.db"
    evidence_dir: str = "data/evidence"
    retain_ng_days: int = 180
    retain_suspect_days: int = 30
    retain_ok_days: int = 7


@dataclass
class ServiceConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    model_switch_window_ms: int = 1000


@dataclass
class IOConfig:
    plc_protocol: str = "modbus_tcp"
    ng_signal_hold_ms: int = 50
    end_to_end_plc_ms: int = 120
    multi_cam_sync_ms: float = 1.0


@dataclass
class SelfCheckConfig:
    gradient_drop_ratio: float = 0.30
    laplacian_drop_ratio: float = 0.30
    brightness_drift_ratio: float = 0.15
    conf_median_window: int = 100
    conf_median_drop_ratio: float = 0.40


@dataclass
class DriftConfig:
    benchmark_dir: str = "data/benchmark"
    benchmark_size: int = 300
    period: str = "weekly"
    map_drop_alert_pt: float = 3.0
    per_class_drop_alert_pt: float = 5.0


@dataclass
class AppConfig:
    project: dict[str, Any] = field(default_factory=dict)
    model: ModelConfig = field(default_factory=ModelConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    calib: dict[str, Any] = field(default_factory=dict)
    sahi: SlicingConfig = field(default_factory=SlicingConfig)
    verify: VerifyConfig = field(default_factory=VerifyConfig)
    io: IOConfig = field(default_factory=IOConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)
    selfcheck: SelfCheckConfig = field(default_factory=SelfCheckConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)

    # 供版本管理 / 现场临时覆盖的阈值快照来源
    _raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def threshold_snapshot(self) -> dict[str, Any]:
        """生成判定阈值快照，写入 judge_trace，保证历史可复现（5.5）。"""
        return {
            "conf": self.model.conf_threshold,
            "judge": self.model.judge_threshold,
            "nms_iou": self.model.nms_iou,
            "merge_iou": self.judge.merge_iou,
            "min_area": self.judge.min_area,
            "cls_thresholds": dict(self.judge.cls_thresholds),
            "suspect_band_ratio": self.judge.suspect_band_ratio,
        }

    def cls_threshold(self, name: str) -> float:
        """返回某类的判定阈值，缺省用全局 judge_threshold。"""
        return self.judge.cls_thresholds.get(name, self.model.judge_threshold)


def _nested(d: dict, path: str, default: Any = None) -> Any:
    cur: Any = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def load_config(path: str | None = None) -> AppConfig:
    """加载 YAML 配置；之后允许环境变量覆盖关键项（DPD_* 前缀）。"""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "default.yaml")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = AppConfig(_raw=raw)
    cfg.project = raw.get("project", {})

    m = raw.get("model", {})
    cfg.model = ModelConfig(
        class_names=m.get("class_names", []),
        class_codes=m.get("class_codes", []),
        input_size=int(m.get("input_size", 640)),
        conf_threshold=float(m.get("conf_threshold", 0.25)),
        judge_threshold=float(m.get("judge_threshold", 0.45)),
        nms_iou=float(m.get("nms_iou", 0.45)),
        weights=m.get("weights", "models/best.pt"),
    )

    j = raw.get("judge", {})
    cfg.judge = JudgeConfig(
        min_area=int(j.get("min_area", 30)),
        merge_iou=float(j.get("merge_iou", 0.3)),
        cls_thresholds=j.get("cls_thresholds", {}),
        trace_ok_sample_rate=float(j.get("trace_ok_sample_rate", 0.01)),
    )

    r = raw.get("runtime", {})
    cfg.runtime = RuntimeConfig(
        backend=r.get("backend", "onnxruntime"),
        precision=r.get("precision", "fp16"),
        max_batch=int(r.get("max_batch", 1)),
        device=r.get("device", "cuda:0"),
        detect_timeout_ms=int(r.get("detect_timeout_ms", 200)),
    )

    p = raw.get("preprocess", {})
    cfg.preprocess = PreprocessConfig(
        pad_value=int(p.get("pad_value", 114)),
        clahe_clip=float(p.get("clahe_clip", 2.0)),
        clahe_tile=int(p.get("clahe_tile", 8)),
        distortion_correction=bool(p.get("distortion_correction", False)),
        normalize_mean=p.get("normalize_mean", [0.0, 0.0, 0.0]),
        normalize_std=p.get("normalize_std", [1.0, 1.0, 1.0]),
    )

    cfg.calib = raw.get("calib", {})
    s = raw.get("sahi", {})
    cfg.sahi = SlicingConfig(
        enabled=bool(s.get("enabled", False)),
        overlap=float(s.get("overlap", 0.2)),
        slice_size=int(s.get("slice_size", 640)),
        merge_iou=float(s.get("merge_iou", 0.5)),
    )

    v = raw.get("verify", {})
    cfg.verify = VerifyConfig(
        standard_samples_dir=v.get("standard_samples_dir", "data/standard_samples"),
        lock_on_fail=bool(v.get("lock_on_fail", True)),
        fail_threshold=float(v.get("fail_threshold", 0.20)),
    )

    cfg.io = IOConfig(**{k: v.get(k, raw.get("io", {}).get(k)) for k in IOConfig.__dataclass_fields__})
    cfg.storage = StorageConfig(**{k: v.get(k, raw.get("storage", {}).get(k)) for k in StorageConfig.__dataclass_fields__})
    cfg.service = ServiceConfig(**{k: v.get(k, raw.get("service", {}).get(k)) for k in ServiceConfig.__dataclass_fields__})
    cfg.selfcheck = SelfCheckConfig(**{k: v.get(k, raw.get("selfcheck", {}).get(k)) for k in SelfCheckConfig.__dataclass_fields__})
    cfg.drift = DriftConfig(**{k: v.get(k, raw.get("drift", {}).get(k)) for k in DriftConfig.__dataclass_fields__})

    # 环境变量覆盖（前缀 DPD_），例如 DPD_RUNTIME_BACKEND=pytorch
    for env_key, env_val in os.environ.items():
        if not env_key.startswith("DPD_"):
            continue
        _, *parts = env_key.lower().split("_")
        section = parts[0]
        if section in ("runtime", "judge", "model", "preprocess", "verify", "sahi"):
            sub = getattr(cfg, section)
            key = "_".join(parts[1:])
            setattr(sub, key, _coerce(env_val))

    return cfg


def _coerce(val: str) -> Any:
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def save_config(cfg: AppConfig, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg._raw, f, allow_unicode=True, sort_keys=False)
