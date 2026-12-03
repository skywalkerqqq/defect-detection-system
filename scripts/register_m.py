"""注册 yolov8m 冲刺版本，并修正历史版本的 weights 路径。

历史问题：v1.1.0 / v1.2.0 都指向 models/best.pt，导致回滚/切换实际加载同一份权重。
这里把每个版本绑定到各自的独立权重文件（sha256 前 16 位随注册写入，可回溯核对）。
"""
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.versioning import ModelRegistry  # noqa: E402


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


# 1) 修正历史版本指向（各自独立权重文件）
reg = ModelRegistry(os.path.join("data", "models", "registry.json"))
fix = {
    "v1.1.0-neudet-yolov8n": "models/best_n.pt",
    "v1.2.0-neudet-yolov8s": "models/best_s.pt",
}
for ver, rel in fix.items():
    if ver in reg.data["versions"]:
        reg.data["versions"][ver]["weights"] = os.path.abspath(rel)
        reg.data["versions"][ver]["metrics"]["sha256_16"] = sha16(rel)
        print(f"[fix] {ver} -> {rel} sha={sha16(rel)}")

# 2) 注册 m 版本
m_path = os.path.abspath("models/best_m.pt")
reg.register(
    "v1.3.0-neudet-yolov8m", m_path, "ds-train-neu-det",
    {
        "note": "yolov8m 120ep merged-split (train1386/monitor120, test untouched); best@epoch89",
        "sha256_16": sha16(m_path),
        "params": "25.84M",
        "mAP50": 0.7703,
        "mAP50_95": 0.4405,
        "precision": 0.729,
        "recall": 0.732,
        "latency_p99_ms": {"pytorch-fp16": 65.27, "pytorch-fp32": 83.71,
                           "onnxruntime-cpu-fp32": 1315.88},
        "deploy_note": "ORT-CPU 回退后端 P99 1316ms 超 AC-07 200ms 门槛，"
                       "仅在 GPU FP16 / TensorRT 部署档启用",
    },
    "cli",
)

# 3) 保持 s 为激活版本（唯一在全后端满足 AC-07 的版本）
reg.data["active"] = "v1.2.0-neudet-yolov8s"
reg._save()

# 4) models/best.pt / best.onnx 与激活版本保持一致（交付默认档 = s）
shutil.copy("models/best_s.pt", "models/best.pt")
shutil.copy("models/best_s.onnx", "models/best.onnx")
print("[sync] models/best.pt + best.onnx 已同步为 v1.2.0 (s)")

print(json.dumps({k: (v["weights"], v["metrics"].get("mAP50"))
                  for k, v in reg.data["versions"].items()}, ensure_ascii=False, indent=2))
print("active =", reg.data["active"])
