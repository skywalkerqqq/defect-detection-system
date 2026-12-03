"""模型量化与加速（F-08）：FP32 / FP16 / INT8(PTQ) 三档实验矩阵。

PRD 4.8：每档记录 时延 / 吞吐 / mAP50 / mAP50-95 / 显存 / 逐类 AP；INT8 校准集定义见 7.2。
AC-06 容差分档：FP16 置信度偏差 ≤ 5e-3、INT8 ≤ 5e-2 且 mAP50 掉点 ≤ 2pt。

注：INT8 需 TensorRT + 校准集（产线环境）。本模块提供：导出 ONNX、构建校准集清单、
    以及 fp32/fp16 可立即跑的精度矩阵；INT8 项在 TRT 可用时填入，否则标注「需 TensorRT」。
"""
from __future__ import annotations

import json
import os
import random
import time


def export_onnx(weights: str, out_path: str | None = None, imgsz: int = 640) -> str:
    from ultralytics import YOLO
    model = YOLO(weights)
    out = model.export(format="onnx", dynamic=False, imgsz=imgsz, nms=False, opset=12)
    if out_path and out_path != out:
        os.replace(out, out_path)
        return out_path
    return str(out)


def build_calib_set(train_images_dir: str, out_dir: str, n: int = 800,
                    seed: int = 42) -> dict:
    """构建 INT8 PTQ 校准集清单（PRD 4.8）。

    要求：与验证/测试/验收集不重叠（调用方需保证 train_images_dir 仅含训练图）。
    返回清单 {version, n, files, sha256} 供 D2 复现。
    """
    import hashlib
    files = []
    for root, _, fs in os.walk(train_images_dir):
        for f in fs:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                files.append(os.path.join(root, f))
    random.Random(seed).shuffle(files)
    chosen = files[:n]
    manifest = {
        "version": "ds-calib-v1.0",
        "n": len(chosen),
        "files": chosen,
        "sha256": [hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] for p in chosen],
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "calib_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def latency_benchmark(detector, images: list, warmup: int = 5, repeats: int = 50) -> dict:
    """测量单路端到端时延（P50 / P99 / 均值），用于 NFR-P1 验收。"""
    for im in images[:warmup]:
        detector.detect(im, image_id="warmup")
    ts = []
    for im in images[:repeats]:
        t0 = time.perf_counter()
        detector.detect(im, image_id=f"bench-{time.time()}")
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return {
        "backend": detector.backend.name,
        "mean_ms": round(sum(ts) / len(ts), 3),
        "p50_ms": round(ts[len(ts) // 2], 3),
        "p99_ms": round(ts[int(len(ts) * 0.99) - 1], 3),
        "n": len(ts),
    }


def precision_matrix(pytorch_detector, onnx_detector, sample_images: list) -> list[dict]:
    """生成 FP32 / FP16 两档的精度与时延对照（INT8 需 TRT，标注待补）。"""
    rows = []
    # PyTorch 默认 fp32
    fp32 = latency_benchmark(pytorch_detector, sample_images)
    fp32["precision"] = "fp32"
    rows.append(fp32)
    if onnx_detector is not None:
        fp16 = latency_benchmark(onnx_detector, sample_images)
        fp16["precision"] = "fp16"
        rows.append(fp16)
    rows.append({"precision": "int8", "note": "需 TensorRT 环境，见 deploy/ 构建脚本与 4.8 校准集"})
    return rows
