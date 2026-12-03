# D7 可运行 Demo 说明

> 对应 PRD 第 10 章 D7、G7。本演示**不是合成数据链路演示**——它使用真实 NEU-DET
> 数据训练，含完整判定链、三后端、看板、复核工作台与验收测量脚本。

## 1. 演示范围

| 模块 | 状态 | 入口 |
|---|---|---|
| F-01 检测 + F-03 判定链 + judge_trace | ✅ | `POST /v1/detect` |
| F-02 预处理（CLAHE/letterbox/畸变钩子） | ✅ | `src/pipeline/preprocess.py` |
| F-04 三后端（PyTorch/ONNX/TRT 回退链） | ✅ | 配置 `runtime.backend` |
| F-05 存储 + 证据图 + 轨迹留存策略 | ✅ | `data/inspection.db` |
| F-06 统计看板（7 指标 + 下钻） | ✅ | `/dashboard.html` |
| F-07 传统算子对照 | ✅ | `src/traditional.py` |
| F-08 量化导出（ONNX；INT8 需 TRT） | ✅ | `src/cli export` |
| F-09 切片推理 | ✅ | 配置 `sahi.enabled` |
| F-10 自检告警 | ✅ | 随 detect 实时返回 `selfcheck_alerts` |
| F-11 标准片校验 + 污染锁定 | ✅ | `src.cli standard --contaminate` |
| F-12 复核工作台 | ✅ | `/workbench.html` |
| F-13 版本管理/回滚 | ✅ | `/v1/model/*` |
| F-14 漂移监控 | ✅ | `/v1/drift/run` |

## 2. 快速开始（已训练好的权重）

```bash
# 1) 启动服务（默认加载 registry 中的激活版本）
python -m src.cli serve --port 8000

# 2) 打开
#    http://127.0.0.1:8000/dashboard.html   统计看板
#    http://127.0.0.1:8000/workbench.html   复核工作台
```

若 `data/` 为空（首次克隆），按顺序执行：

```bash
python -m src.cli prepare          # 下载真实 NEU-DET（Kaggle 镜像）+ 负样本构建
python -m src.cli train --epochs 60
python -m src.cli export           # 导出 ONNX（NMS 留在部署侧）
python -m src.cli standard         # 标准片基准（自洽演示基准）
python -m src.cli seed --n 150     # 灌入演示数据（看板/工作台立即可看）
python -m src.cli serve --port 8000
```

完整一条命令（数据→训练→导出→注册→标准片→灌数据）：`python -m src.cli demo`。
无外网环境加 `--synthetic` 走合成数据回退。

## 3. 验收测量（PRD §9）

```bash
python -m src.cli eval --n 200      # mAP / 逐类 AP / 时延分位 / 三后端一致性
python -m src.cli standard --contaminate   # AC-11 污染锁定验证
python -m pytest tests/ -q          # 单元测试（判定链/解码/NMS/反算）
```

输出：`data/eval/report.json`（机器可读）+ `data/eval/summary.md`（可贴 D6）。
当前实测结论见 D6（mAP50 0.7525、P99 34ms、三后端偏差 0.04px/7e-4、console 0 报错）。

## 4. 接口自测示例

```bash
# 检测（真实测试图）
curl -F "image=@data/neu_det/test/images/scratches_0001.jpg" \
     -F "image_id=DEMO-001" -F "station=ST-01" -F "batch=B20261022" \
     http://127.0.0.1:8000/v1/detect

# 单件判定轨迹（看板下钻同源）
curl http://127.0.0.1:8000/v1/trace/DEMO-001

# 复核队列 + 人工裁定
curl "http://127.0.0.1:8000/v1/review/queue?limit=5"
curl -X POST http://127.0.0.1:8000/v1/review/adjudicate -H "Content-Type: application/json" \
     -d '{"image_id":"rolled-in_scale_0178","verdict":"NG","by":"质检员"}'

# 模型版本 / 切换 / 回滚
curl http://127.0.0.1:8000/v1/model/versions
curl -X POST http://127.0.0.1:8000/v1/model/switch -H "Content-Type: application/json" -d '{"version":"v1.2.0-neudet-yolov8s"}'
curl -X POST http://127.0.0.1:8000/v1/model/rollback -H "Content-Type: application/json" -d '{"version":"v1.2.0-neudet-yolov8s"}'

# 漂移监控重跑（benchmark 180 张冻结集）
curl http://127.0.0.1:8000/v1/drift/run
```

## 5. 演示数据口径（看板数字怎么读）

- 演示库中的检测记录来自 NEU-DET **测试集抽样**——该集合全是缺陷片，因此 NG 占比 ~81%，
  这**不代表产线合格率**（真实产线绝大部分是 OK 件）。
- 合格率、P50/P95/P99 时延、丢弃原因分布等指标的正确性可由 `image_id` 逐条下钻复核。
- 模型版本列演示了多版本并存（`v1.1.0-neudet-yolov8n` 轻量对照版与 `v1.2.0-neudet-yolov8s` 交付版，可用 `/v1/model/switch` 互切）。

## 6. 已知限制（演示环境）

- 无物理相机：采集段时延（acquisition）未计入，NFR-P1 全链路实测需在目标硬件 M4 完成。
- TensorRT 未装：`runtime.backend=tensorrt` 自动回退 onnxruntime（再回退 pytorch），回退链有日志。
- 良品误判率（AC-03）无法在本数据集上测量（NEU-DET 无良品样本，见 D6 §4）。
- 标准片基准为脚本自建（自洽），正式基准须由质量部冻结签版（D8 §6 C-4）。
