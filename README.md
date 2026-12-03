<div align="center">

# 🔍 工业缺陷检测视觉系统

**Industrial Defect Detection System · YOLOv8 · NEU-DET**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-YOLOv8-orange)](https://github.com/ultralytics/ultralytics)
[![Dataset](https://img.shields.io/badge/Dataset-NEU--DET-blue)](docs/D8_dataset_license.md)
[![API](https://img.shields.io/badge/API-FastAPI-009485?logo=fastapi&logoColor=white)](docs/D3_architecture.md)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-lightgrey)](docs/D6_test_report.md)

[🇨🇳 中文](README.md) · [🇺🇸 English](README_EN.md)

</div>

---

## 📌 项目简介

依据 PRD《工业缺陷检测视觉系统 V1.1》（PRD-CV-QC-001）实现的端到端缺陷检测系统。面向钢材表面 6 类缺陷（NEU-DET），覆盖数据准备、训练、量化、导出、三后端推理、五层判定链、复核工作台与验收测量。

> **实测口径**：当前激活版本 `v1.3.0-neudet-yolov8m`，测试集 mAP50 **0.7703**、mAP50-95 **0.4405**；pytorch-fp16 单路 P99 **63.82 ms**。mAP 未达 PRD 门槛 0.85 / 0.55，详见[诚实声明](#-诚实声明)。

## ✨ 核心特性

| 特性 | 说明 |
|------|------|
| 🧠 三后端推理 | PyTorch / ONNX Runtime / TensorRT 回退链，raw 输出同构 |
| ⚖️ 五层判定链 | 置信度初筛 → NMS → 逐类阈值 → 面积过滤 → 聚类合并，全程 `judge_trace` 可回放 |
| 🧩 14 个功能模块 | F-01～F-14 全部落地，含版本回滚、漂移监控、标准片锁定 |
| 🖥️ 离线可跑看板 | 统计看板 + 复核工作台，纯前端静态页 |
| 🔧 阈值外置 | 全部阈值在 `config/default.yaml`，现场调整无需改代码 |

## 🚀 快速开始

```bash
# 1. 环境（Python ≥ 3.10；CUDA 版 torch 需单独安装）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 2. 准备数据（真实 NEU-DET；不可达时 --synthetic 回退合成数据）
python -m src.cli prepare

# 3. 训练 → 导出 → 验收
python -m src.cli train --epochs 60
python -m src.cli export
python -m src.cli eval --n 200

# 4. 启动服务与看板
python -m src.cli serve --port 8000
# 看板 http://127.0.0.1:8000/dashboard.html
# 工作台 http://127.0.0.1:8000/workbench.html
```

> ⚠️ 仓库**不含**数据集、预训练权重与训练中间产物（体积与许可原因）。数据通过 `prepare` 下载/生成，权重通过 `train` 训练得到。

## 🧰 命令行

| 命令 | 说明 |
|------|------|
| `prepare` | 下载真实 NEU-DET（Kaggle 镜像）+ VOC→YOLO 转换 + 分层切分 + 负样本 |
| `train --epochs N` | 训练（COCO 预训练迁移；不可达自动 from-scratch） |
| `export` | 导出 ONNX（opset12，dynamic=False，nms=False） |
| `eval [--n 200]` | 精度 / 时延 / 三后端一致性测量 |
| `standard [--contaminate]` | 标准片校验 + 镜头污染锁定验证 |
| `seed --n 150` | 灌演示数据 |
| `serve` | 启动 FastAPI 检测服务（含看板 / 工作台） |

## 📊 验收结果（实测）

| 指标 | 实测 | PRD 门槛 | 判定 |
|------|------|----------|------|
| mAP50 | 0.7703 | ≥ 0.85 | ❌ 未达标 |
| mAP50-95 | 0.4405 | ≥ 0.55 | ❌ 未达标 |
| 单路时延 P99（pytorch-fp16） | 63.82 ms | < 200 ms | ✅ 通过 |
| PyTorch↔ONNX 框偏差 | 0.09 px | ≤ 1 px | ✅ 通过 |
| PyTorch↔ONNX 置信度偏差 | 0.0005 | ≤ 1e-3 | ✅ 通过 |

逐类 AP50：scratches 0.928、patches 0.894、inclusion 0.849、pitted_surface 0.788、rolled-in_scale 0.731、crazing 0.432。原始数据见 [`data/eval/summary.md`](data/eval/summary.md) 与 [`docs/D6_test_report.md`](docs/D6_test_report.md)。

## ⚠️ 诚实声明

1. 📉 **精度未达标**：mAP50 0.7703 < 0.85；差距来自 crazing 类物理难度（AP50 仅 0.43）与每类约 300 张的训练规模。
2. 🚫 **良品误判率无法测量**：NEU-DET 仅含缺陷样本，无良品；产线口径需现场 ≥600 张良品图。
3. 📈 **看板演示数据 NG 占比约 81%**：演示库灌的是缺陷测试集，不代表产线合格率。
4. 📜 **许可红线**：项目代码为 MIT；但 ultralytics 依赖为 AGPL-3.0，NEU-DET 数据集仅限学术使用且无正式 LICENSE。详见 [`docs/D8_dataset_license.md`](docs/D8_dataset_license.md)。

## 📁 目录结构

```
config/default.yaml    # 全部阈值外置
src/                   # 数据 / 模型后端 / 判定链 / 服务 / 版本 / 漂移 / 量化
tests/                 # 单元测试
docs/                  # D2–D8 交付文档
web/                   # 看板 + 复核工作台（纯前端）
deploy/                # Dockerfile + docker-compose
scripts/               # 训练 / 评估 / 导出 / 截图脚本
data/eval/             # 验收测量报告
```

## 📄 许可

项目代码采用 [MIT License](LICENSE) — **MIT © skywalkerqqq**。第三方依赖与数据集许可另行遵守，见 [`docs/D8_dataset_license.md`](docs/D8_dataset_license.md)。

## 👤 作者

**skywalkerqqq**
