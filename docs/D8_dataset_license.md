# D8 数据集与许可登记表

> 对应 PRD 第 10 章 D8、§7.2.2、§5.4、RK-10、AC-18。
>
> 红线：**代码许可（AGPL）与数据许可是两条独立的合规线**。模型权重若用受限数据集训练，
> 交付时必须说清权重是否受该数据集许可约束。

## 1. 本项目实际使用的数据

| 项 | 内容 |
|---|---|
| 数据集 | NEU-DET（东北大学热轧带钢表面缺陷数据库，200×200 灰度图，Pascal VOC 框标注） |
| 获取渠道 | Kaggle 公开镜像 `danielfinez/neu-det-steel-surface-defect-detection-dataset`（原始出处 Northeastern University） |
| 压缩包 | `data/_cache/neu-det.zip`，27,778,270 字节 |
| 压缩包 SHA256 | `e481b82363f7dd4a2f58c085c4820f705bc057f3e80b7853185e42db6b789095` |
| 本地清单 | `data/neu_det/manifest.sha256`（3896 行，逐文件哈希，可复算） |
| 清单汇总摘要 | `87ce40269478185bad7fb8ebb373e80714daea72acbc7436911dc3abbfa9b85a` |
| 类别 | crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches（6 类） |
| 标注实例数 | 4189 个框（crazing 689、inclusion 1011、patches 881、pitted_surface 432、rolled-in_scale 628、scratches 548） |
| 数据版本号 | `ds-train-neu-det`（冻结方式：`manifest.sha256` + `manifest.digest`，PRD 7.5） |

## 2. 本地切分（可复现，`python -m src.cli prepare` 生成）

| 切分 | 数量 | 用途 | 是否参与训练 |
|---|---|---|---|
| train | 1122 + **120 负样本** | 训练（负样本=标注框外干净区裁切，空标签） | 是 |
| val | 240 + 24 负样本 | 训练期验证 / 早停 | 否（仅选模型） |
| test | 240 | 验收精度（AC-01/02/05） | 否 |
| benchmark | 180 | 漂移监控冻结集（F-14） | **永不训练、永不调参** |
| standard | 18 | 标准片校验（缺陷片，F-11） | 否 |
| standard（良品） | 8 | 真实图「标注框外」干净区裁 200×200 | 否 |

> **为什么必须有负样本**：NEU-DET 是「只有缺陷样本」的数据集，没有良品/背景图。
> 纯缺陷数据训出的检测器对任意均匀钢面都会输出缺陷框（实测 8 张干净面全部判 NG，
> 详见 D6 §4），产线上等于 100% 过杀。负样本从真实图的标注框之外裁出，是唯一
> 不引入外部数据又能教会模型「背景」的手段。

> 切分按类别分层，每类先进 benchmark（30 张）与 standard（3 张），其余 70/15/15 进
> train/val/test。因此每类在各切分中的占比一致，不存在某类只在训练集出现的偏斜。

## 3. 数据集许可登记

| 数据集 | 规模 | 类别 | 许可状态 | 商用风险 | 本项目用途 | 处置 |
|---|---|---|---|---|---|---|
| **NEU-DET** | 1800 图 / 4189 框 | 6 | 学术使用，**无正式 LICENSE 文件** | 中 | **已用于训练、测试、benchmark、标准片** | 内部验证可接受；对外交付产品前须取得东北大学书面许可，或改为自采数据重训 |
| Severstal | 12568（5902 无缺陷） | 4 | Kaggle 竞赛条款 | 中 | 未使用（良品验收集改为 NEU 干净区裁切） | 若启用需单独评审 |
| GC10-DET | 3570 原始 | 10 | 仓库未声明 LICENSE | 高 | 未使用 | 先联系作者 |
| DAGM 2007 | 16100 | 10 | 学术基准（合成） | 低 | 未使用 | 可自由用于研究 |
| MVTec AD | 5354 | 15 | CC BY-NC-SA 4.0 | 高（禁商用） | 未使用 | **禁止任何商用交付** |
| 合成数据生成器 | 按需 | 6 | 本项目自生成，可自由使用 | 无 | 真实数据不可达时的回退路径（`prepare --synthetic`） | 无限制 |

**权重许可结论**：当前 `models/best.pt` 由 NEU-DET 训练得到。数据许可未明示商用授权，
因此该权重**仅限内部验证与演示**；对外销售需①取得 NEU-DET 书面许可，或②用客户自采数据重训。

## 4. 代码与运行时许可

| 组件 | 许可 | 备注 |
|---|---|---|
| PyTorch | BSD-3 | — |
| ultralytics (YOLOv8) | **AGPL-3.0** | 闭源商用需购买 Ultralytics 商业授权（OQ-01）；替代路线：YOLOX / PaddleDetection（Apache-2.0，PRD 8.2） |
| ONNX | Apache-2.0 | — |
| ONNX Runtime | MIT | — |
| TensorRT | NVIDIA 专有（随 SDK 免费使用） | 产线环境提供 |
| OpenCV | Apache-2.0 | — |
| FastAPI / Uvicorn | MIT / BSD-3 | — |
| torchvision（NMS） | BSD-3 | 部署侧 NMS 实现 |

> AGPL 的影响面是**分发**：内部部署给自家产线不触发；把系统作为产品卖给客户则触发。
> 这是本项目最大的许可风险项，与数据集许可相互独立，不能互相抵消。

## 5. 冻结与复算方法（PRD 7.5「有清单、有哈希、有版本号、能复算」）

```bash
# 复算清单摘要，与 manifest.digest 比对
python - <<'EOF'
import hashlib, pathlib
root = pathlib.Path("data/neu_det")
lines = []
for split in ["train","val","test","benchmark","standard"]:
    for sub in ["images","labels"]:
        d = root/split/sub
        if d.is_dir():
            for p in sorted(d.iterdir()):
                h = hashlib.sha256(p.read_bytes()).hexdigest()
                lines.append(f"{h}  {p.relative_to(root).as_posix()}")
lines.sort()
print(hashlib.sha256("\n".join(lines).encode()).hexdigest())
EOF
# 期望输出 ee81e46f...050db82d
```

## 6. 待补合规动作

| 编号 | 动作 | 责任方 | 阻塞什么 |
|---|---|---|---|
| C-1 | 向东北大学申请 NEU-DET 商用许可，或确认仅内部使用 | 法务 + 算法 | 对外交付 |
| C-2 | 决定 ultralytics AGPL 处置：购买商业授权 / 换 Apache-2.0 检测器 | 架构 | 对外交付 |
| C-3 | 客户现场自采数据采集与标注（含工位、批次、光照覆盖） | 算法 + 现场 | 上线精度承诺 |
| C-4 | 标准片基准值由质量部正式冻结并签版（当前基准由 `src.cli standard` 自建，仅演示自洽） | 质量部 | AC-11 正式验收 |
