# D3 系统架构与接口文档（含 3 张必要图）

> 对应 PRD 第 10 章 D3、§6.1 五层架构、§6.4 接口契约、§6.6 现场集成契约。

## 一、系统分层与部署图

```mermaid
flowchart TB
    subgraph 采集层
        CAM[工业相机/光源/触发传感器]
    end
    subgraph 推理层
        DC[畸变校正] --> PRE[预处理 letterbox+CLAHE]
        PRE --> INF[模型推理]
        INF --> POST[NMS+坐标反算]
        POST --> JUD[五层判定链+judge_trace]
    end
    subgraph 服务层
        SVC[FastAPI 检测服务]
        Q[任务队列/结果路由]
    end
    subgraph 数据层
        DB[(SQLite 判定记录+judge_trace)]
        OBJ[证据图对象存储]
        CFG[配置中心/版本注册]
    end
    subgraph 应用层
        DASH[统计看板]
        WB[复核工作台]
        MM[模型管理+回滚]
        SV[标准片校验]
    end
    CAM --> SVC
    JUD --> SVC
    SVC --> Q --> DB
    Q --> OBJ
    SVC --> DASH & WB & MM & SV
    CFG -.版本/阈值.-> SVC
```

部署形态：单机常驻服务（产线确定性时延，拒绝 Serverless 冷启动）。Docker 容器 + 看门狗；
Jetson 用裸机 + systemd（见 D5）。

## 二、在线检测时序图（含 PLC 交互）

```mermaid
sequenceDiagram
    participant PLC as PLC/触发传感器
    participant CAM as 相机
    participant SVC as 检测服务
    participant M as 模型后端
    participant DB as 数据库
    participant IO as 剔除机构

    PLC->>CAM: 硬触发(24V, ≥1ms)
    CAM->>SVC: 图像(bytes, ≤12ms 采集传输)
    SVC->>M: 预处理→推理→NMS→五层判定
    M-->>SVC: 缺陷列表+verdict+judge_trace(≤72ms)
    SVC->>DB: 异步落库(不计入端到端)
    SVC->>IO: IO 输出 NG 信号(端到端≤120ms)
    SVC->>PLC: 心跳(每1s)
    Note over SVC,IO: 端到端软件链路 P99≤80ms(NFR-P1) + 机械 40ms = PLC 契约 120ms
```

## 三、判定链路流程图（对齐 4.3.1 执行顺序表）

```mermaid
flowchart LR
    A[① 模型前向<br>raw_candidates] --> B[② 置信度初筛 ≥0.25]
    B --> C[③ NMS IoU0.45]
    C --> D[④ 类别阈值 逐类]
    D -->|通过| E[⑤ 面积过滤 ≥30px]
    D -->|区间| S[SUSPECT 疑似]
    E --> F[⑥ 聚类合并 IoU0.3<br>取最大置信度/并集面积]
    F --> G[⑦ 合并后面积复检 ≥30px]
    G --> H{⑧ 整体判定}
    H -->|最终框≥1| NG[NG]
    H -->|仅疑似| SU[SUSPECT]
    H -->|无| OK[OK]
```

**三条硬约束（修复 V1.0 漏判路径）：**
1. 步骤⑦不可省略（合并后面积复检）。
2. 合并(IoU0.3)与 NMS(IoU0.45)是两个不同目的的操作，不可互相替代。
3. 疑似框不参与面积过滤后的判定，但必须记录（judge_trace）。

## 四、接口契约（§6.4）

| 接口 | 方法 | 说明 |
|------|------|------|
| `/v1/detect` | POST | 图像检测，支持 `judge_threshold`/`conf_threshold` 覆盖与 `image_id` 幂等 |
| `/v1/model/switch` | POST | 切换版本，窗口 ≤ 1s |
| `/v1/model/rollback` | POST | **回滚**版本（V1.1 新增），窗口 ≤ 1s |
| `/v1/model/versions` | GET | 版本清单 |
| `/v1/verify/standard-samples` | POST | 触发标准片校验 |
| `/v1/verify/status` | GET | 锁定状态 |
| `/v1/trace/{image_id}` | GET | 单件 judge_trace |
| `/v1/stats` | GET | 看板统计 |
| `/v1/review/queue` | GET | 复核队列（SUSPECT） |
| `/v1/review/adjudicate` | POST | 人工裁定 |
| `/v1/drift/run` | GET | 漂移监控重跑 |
| `/v1/alerts` | GET | 自检告警 |
| `/v1/health` | GET | 健康检查 |

## 五、三后端同构设计（F-04 / AC-06）

导出 ONNX 时 `dynamic=False`、`nms=False`。三后端都输出 `[1, 4+nc, N]` 的 raw 张量
（坐标在 640 输入系，类别为 logits），由 `pipeline` 统一做 sigmoid + 解码 + NMS + 判定，
保证逐层可对齐验证。容差按后端分档（PRD 9.1 AC-06）：

| 对比对 | 框偏差 | 置信度偏差 | mAP50 掉点 |
|--------|--------|------------|-------------|
| PyTorch FP32 ↔ ONNX FP32 | ≤1px | ≤1e-3 | 0 |
| PyTorch FP32 ↔ TRT FP16 | ≤1px | ≤5e-3 | ≤0.3pt |
| PyTorch FP32 ↔ TRT INT8 | ≤2px | ≤5e-2 | ≤2pt |
