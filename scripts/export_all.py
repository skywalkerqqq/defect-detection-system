"""为每个已注册版本导出配套 ONNX（后端按 weights.replace('.pt','.onnx') 定位）。

换模型不重导 ONNX 会让 AC-06 一致性出现上百 px 假偏差（见 HANDOVER §7-4）。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.quantize import export_onnx  # noqa: E402
for tag in ("best_s", "best_m"):
    src = os.path.join(ROOT, "models", f"{tag}.pt")
    dst = os.path.join(ROOT, "models", f"{tag}.onnx")
    if not os.path.exists(src):
        print(f"[skip] {src} 不存在")
        continue
    out = export_onnx(src, dst)
    print(f"[export] {out}  {os.path.getsize(out)/1e6:.1f} MB")
print("EXPORT_ALL_DONE")
