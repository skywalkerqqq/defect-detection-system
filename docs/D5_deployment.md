# D5 部署手册（含 Docker、排障、回滚）

> 对应 PRD 第 10 章 D5、§8.4、F-13。

## 1. 部署形态

- 研发/演示：单机 `python -m src.cli serve`（Windows / Ubuntu）
- 产线：Docker 容器 + 看门狗（Jetson 用裸机 + systemd）

## 2. Docker

```bash
cd deploy
docker compose up -d --build
# 服务：http://<host>:8000/dashboard.html
```

`Dockerfile` 基于 `nvidia/cuda:12.4-runtime`（产线 TensorRT 后端需 `nvidia/cuda:12.4-devel` +
TensorRT 安装）。演示用 PyTorch 后端即可。

## 3. 配置

所有阈值外置 `config/default.yaml`（对齐 PRD 附录 C）。现场改阈值无需重新发版：
- 环境变量覆盖：`DPD_RUNTIME_BACKEND=onnxruntime`、`DPD_JUDGE_MIN_AREA=25`
- 或 `POST /v1/detect` 带 `judge_threshold` 单次覆盖

## 4. 回滚操作（F-13）

```bash
# 查看版本
curl http://localhost:8000/v1/model/versions
# 回滚到上一版本
curl -X POST http://localhost:8000/v1/model/rollback -H 'Content-Type: application/json' \
     -d '{"version":"v1.0.3"}'
```

回滚窗口 ≤ 1s；回滚后已判定结果在数据库中打标 `verdict_by_version`（由版本注册历史记录），
证据图与 judge_trace 不变。看板可区分显示。

## 5. 现场集成契约（§6.6）

| 项 | 要求 |
|----|------|
| 触发 | 硬触发优先（光电→IO→相机），软触发仅调试 |
| PLC 协议 | Modbus TCP（默认）；西门子可选 Profinet |
| 结果回传 | 触发→判定→IO 输出 NG，端到端 ≤ 120ms |
| 心跳 | 每 1s 写心跳寄存器，连续 3 次无心跳 PLC 报警 |
| ROI | 固定工位固定 ROI；浮动 > ±2mm 改用模板匹配 |
| 多相机 | 同步硬触发，时间戳偏差 ≤ 1ms；整件 verdict 为各路 NG 逻辑或 |

## 6. 排障

| 现象 | 排查 |
|------|------|
| 启动报模型加载失败 | 确认 `models/best.pt` 存在；ONNX 后端需 `models/best.onnx` |
| 检测返回 423 | 标准片校验未通过，服务已锁定；跑 `standard` 重建基线或解锁 |
| 端到端时延超 80ms | 检查硬件档位（NFR-P1）；关掉 sahi 切片；确认 batch=1 |
| 三后端不一致 | 跑 `quantize.precision_matrix` 对照 AC-06 容差 |
| 数据库锁定 | SQLite 单写者；高并发改 PostgreSQL（配置 storage.db 连接串） |
