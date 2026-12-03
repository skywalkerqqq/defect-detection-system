<div align="center">

# 🔍 Industrial Defect Detection System

**YOLOv8 · NEU-DET · End-to-End Visual Quality Inspection**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-YOLOv8-orange)](https://github.com/ultralytics/ultralytics)
[![Dataset](https://img.shields.io/badge/Dataset-NEU--DET-blue)](docs/D8_dataset_license.md)
[![API](https://img.shields.io/badge/API-FastAPI-009485?logo=fastapi&logoColor=white)](docs/D3_architecture.md)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-lightgrey)](docs/D6_test_report.md)

[🇨🇳 中文](README.md) · [🇺🇸 English](README_EN.md)

</div>

---

## 📌 Overview

An end-to-end defect detection system implemented against PRD *Industrial Defect Detection System V1.1* (PRD-CV-QC-001). It covers six steel-surface defect classes (NEU-DET), from data preparation and training through quantization, export, three-backend inference, a five-stage decision chain, a review workbench, and acceptance measurement.

> **Measured status**: active version `v1.3.0-neudet-yolov8m`, test-set mAP50 **0.7703**, mAP50-95 **0.4405**; pytorch-fp16 single-stream P99 **63.82 ms**. mAP is below the PRD thresholds of 0.85 / 0.55 — see [Honest Disclosure](#-honest-disclosure).

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🧠 Three inference backends | PyTorch / ONNX Runtime / TensorRT fallback chain with isomorphic raw outputs |
| ⚖️ Five-stage decision chain | Confidence filter → NMS → per-class thresholds → area filter → cluster merge, fully replayable via `judge_trace` |
| 🧩 14 functional modules | F-01–F-14 all implemented, including version rollback, drift monitoring, and standard-sample lock |
| 🖥️ Offline dashboards | Statistics dashboard and review workbench as pure static front-end pages |
| 🔧 Externalized thresholds | All thresholds in `config/default.yaml`; on-site tuning needs no code changes |

## 🚀 Quick Start

```bash
# 1. Environment (Python >= 3.10; install CUDA torch separately)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. Prepare data (real NEU-DET; --synthetic falls back to synthetic data)
python -m src.cli prepare

# 3. Train → export → evaluate
python -m src.cli train --epochs 60
python -m src.cli export
python -m src.cli eval --n 200

# 4. Start the service and dashboards
python -m src.cli serve --port 8000
# Dashboard http://127.0.0.1:8000/dashboard.html
# Workbench http://127.0.0.1:8000/workbench.html
```

> ⚠️ This repository **excludes** datasets, pretrained weights, and intermediate training artifacts (size and licensing reasons). Data is obtained via `prepare`; weights are produced by `train`.

## 🧰 CLI

| Command | Description |
|---------|-------------|
| `prepare` | Download real NEU-DET (Kaggle mirror) + VOC→YOLO conversion + stratified split + negatives |
| `train --epochs N` | Training (COCO pretrained transfer; falls back to from-scratch if unreachable) |
| `export` | Export ONNX (opset12, dynamic=False, nms=False) |
| `eval [--n 200]` | Measure accuracy / latency / three-backend consistency |
| `standard [--contaminate]` | Standard-sample check + contaminated-lens lock verification |
| `seed --n 150` | Seed demo data |
| `serve` | Start the FastAPI detection service (with dashboards) |

## 📊 Acceptance Results (Measured)

| Metric | Measured | PRD Threshold | Verdict |
|--------|----------|---------------|---------|
| mAP50 | 0.7703 | ≥ 0.85 | ❌ Not met |
| mAP50-95 | 0.4405 | ≥ 0.55 | ❌ Not met |
| Single-stream latency P99 (pytorch-fp16) | 63.82 ms | < 200 ms | ✅ Passed |
| PyTorch↔ONNX box deviation | 0.09 px | ≤ 1 px | ✅ Passed |
| PyTorch↔ONNX confidence deviation | 0.0005 | ≤ 1e-3 | ✅ Passed |

Per-class AP50: scratches 0.928, patches 0.894, inclusion 0.849, pitted_surface 0.788, rolled-in_scale 0.731, crazing 0.432. Raw data in [`data/eval/summary.md`](data/eval/summary.md) and [`docs/D6_test_report.md`](docs/D6_test_report.md).

## ⚠️ Honest Disclosure

1. 📉 **Accuracy below target**: mAP50 0.7703 < 0.85; the gap comes from the intrinsic difficulty of the crazing class (AP50 only 0.43) and ~300 training images per class.
2. 🚫 **Good-product false-positive rate unmeasurable**: NEU-DET contains only defective samples and no good products; a production-grade figure needs ≥600 on-site good samples.
3. 📈 **Demo dashboard shows ~81% NG**: the demo store is seeded from the defective test split, not representative of production yield.
4. 📜 **Licensing boundaries**: project code is MIT; the ultralytics dependency is AGPL-3.0, and the NEU-DET dataset is academic-use only with no formal LICENSE. See [`docs/D8_dataset_license.md`](docs/D8_dataset_license.md).

## 📁 Repository Structure

```
config/default.yaml    # All externalized thresholds
src/                   # Data / model backends / decision chain / service / versioning / drift / quantization
tests/                 # Unit tests
docs/                  # D2–D8 delivery documents
web/                   # Dashboard + review workbench (pure front-end)
deploy/                # Dockerfile + docker-compose
scripts/               # Training / evaluation / export / screenshot scripts
data/eval/             # Acceptance measurement reports
```

## 📄 License

Project code is released under the [MIT License](LICENSE) — **MIT © skywalkerqqq**. Third-party dependencies and datasets are subject to their own licenses; see [`docs/D8_dataset_license.md`](docs/D8_dataset_license.md).

## 👤 Author

**skywalkerqqq**
