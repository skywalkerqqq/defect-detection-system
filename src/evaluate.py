"""验收评估（9.1 / 9.2）：把 PRD 的 AC-01/02/05/06/07 变成可重复执行的测量脚本。

产出：
  data/eval/report.json   机器可读的全量指标
  data/eval/summary.md    可直接贴入 D2 / D6 的表格

用法：
  python -m src.cli eval                 # 全量（mAP + 后端一致性 + 时延）
  python -m src.cli eval --skip-consistency
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from .config import AppConfig


def _load_images(img_dir: str, limit: int | None = None) -> list[str]:
    files = sorted(glob.glob(os.path.join(img_dir, "*")))
    files = [f for f in files if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    return files[:limit] if limit else files


# ---------------------------------------------------------------------------
# AC-01 / AC-02 / AC-05：测试集精度
# ---------------------------------------------------------------------------
def eval_accuracy(weights: str, data_yaml: str, split: str = "test", imgsz: int = 640) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    metrics = model.val(data=data_yaml, split=split, imgsz=imgsz, batch=16, verbose=False,
                        plots=False, project="runs", name="eval", exist_ok=True)
    names = metrics.names
    per_class = {}
    ap50 = np.atleast_1d(np.asarray(metrics.box.ap50, dtype=float))
    ap = np.atleast_1d(np.asarray(metrics.box.ap, dtype=float))
    name_list = list(names.values()) if isinstance(names, dict) else list(names)
    for i, n in enumerate(name_list):
        if i >= ap50.size:
            break
        if ap.ndim == 2:                       # [nc, n_iou]
            ap9595 = float(ap[:, i].mean())
        elif ap.size >= ap50.size:             # [nc] —— 已对 IoU 取均值
            ap9595 = float(ap[i])
        else:
            ap9595 = float(ap.mean())
        per_class[n] = {"ap50": round(float(ap50[i]), 4), "ap50_95": round(ap9595, 4)}
    p, r = metrics.box.mp, metrics.box.mr
    return {
        "split": split,
        "n_images": int(getattr(metrics, "nt_per_class", np.array([])).sum()) if hasattr(metrics, "nt_per_class") else None,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 3) for k, v in (metrics.speed or {}).items()},
        "conf_matrix_top1": None,
    }


# ---------------------------------------------------------------------------
# AC-06：三后端一致性（PyTorch FP32 ↔ ONNX Runtime FP32）
# ---------------------------------------------------------------------------
def _detect_with(detector, image_paths: list[str]) -> list[list[dict]]:
    import cv2

    out = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            out.append([])
            continue
        res = detector.detect(img, image_id=os.path.basename(p))
        out.append([dict(d) for d in res.defects])
    return out


def _match(a: list[dict], b: list[dict]) -> tuple[float, float, int]:
    """同类贪心匹配，返回 (最大框坐标偏差 px, 最大置信度偏差, 未匹配数)。"""
    used = [False] * len(b)
    max_box, max_conf, unmatched = 0.0, 0.0, 0
    for da in a:
        best, best_j = -1.0, -1
        for j, db in enumerate(b):
            if used[j] or db["cls"] != da["cls"]:
                continue
            ba, bb = da["bbox"], db["bbox"]
            ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
            iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
            inter = ix * iy
            ua = (ba[2] - ba[0]) * (ba[3] - ba[1]) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - inter
            iou = inter / ua if ua > 0 else 0.0
            if iou > best:
                best, best_j = iou, j
        if best_j < 0:
            unmatched += 1
            continue
        used[best_j] = True
        db = b[best_j]
        max_box = max(max_box, float(np.max(np.abs(np.array(da["bbox"]) - np.array(db["bbox"])))))
        max_conf = max(max_conf, abs(da["conf"] - db["conf"]))
    unmatched += sum(1 for u in used if not u)
    return max_box, max_conf, unmatched


def eval_consistency(cfg: AppConfig, weights: str, onnx_path: str, image_paths: list[str]) -> dict:
    from .models.backends import OnnxBackend, PyTorchBackend
    from .models.detector import Detector

    torch_be = PyTorchBackend(weights, cfg.runtime.device, precision="fp32")
    det_t = Detector(cfg, weights=weights, backend=torch_be)
    onnx_be = OnnxBackend(onnx_path, cfg.runtime.device, precision="fp32")
    det_o = Detector(cfg, weights=weights, backend=onnx_be)

    t0 = time.perf_counter()
    res_t = _detect_with(det_t, image_paths)
    res_o = _detect_with(det_o, image_paths)

    max_box, max_conf, unmatched = 0.0, 0.0, 0
    verdict_same = 0
    for a, b in zip(res_t, res_o):
        mb, mc, um = _match(a, b)
        max_box, max_conf, unmatched = max(max_box, mb), max(max_conf, mc), unmatched + um
    n = len(image_paths)
    return {
        "pair": "PyTorch FP32 ↔ ONNX Runtime FP32",
        "n_images": n,
        "max_box_dev_px": round(max_box, 3),
        "max_conf_dev": round(max_conf, 6),
        "unmatched_boxes": unmatched,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "acceptance": {"box_px_le_1": max_box <= 1.0, "conf_le_1e-3": max_conf <= 1e-3},
    }


# ---------------------------------------------------------------------------
# AC-07：单路时延分位（后端内一致测量，batch=1）
# ---------------------------------------------------------------------------
def bench_latency(cfg: AppConfig, weights: str, image_paths: list[str], rounds: int = 3) -> dict:
    import cv2

    from .models.backends import OnnxBackend, PyTorchBackend
    from .models.detector import Detector

    imgs = []
    for p in image_paths:
        im = cv2.imread(p)
        if im is not None:
            imgs.append(im)
    out = {}
    variants = [("pytorch-fp16", PyTorchBackend(weights, cfg.runtime.device, "fp16")),
                ("pytorch-fp32", PyTorchBackend(weights, cfg.runtime.device, "fp32"))]
    onnx_path = weights.replace(".pt", ".onnx")
    if os.path.exists(onnx_path):
        variants.append(("onnxruntime-fp32", OnnxBackend(onnx_path, cfg.runtime.device, "fp32")))
    for name, be in variants:
        det = Detector(cfg, weights=weights, backend=be)
        for im in imgs[:5]:        # 预热（CUDA kernel / ORT 图优化）
            det.detect(im, image_id="warmup")
        lat, pre, inf = [], [], []
        for _ in range(rounds):
            for im in imgs:
                r = det.detect(im, image_id="bench")
                lat.append(sum(v for v in r.timings_ms.values() if v) or 0.0)
                pre.append(r.timings_ms.get("preprocess_ms", 0.0))
                inf.append(r.timings_ms.get("inference_ms", 0.0))

        def p(arr, q):
            s = sorted(arr)
            k = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
            return round(s[k], 2)

        out[name] = {
            "n": len(lat),
            "p50_ms": p(lat, .5), "p95_ms": p(lat, .95), "p99_ms": p(lat, .99),
            "preprocess_p50_ms": p(pre, .5), "infer_p50_ms": p(inf, .5),
        }
    return out


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
def run_all(cfg: AppConfig, weights: str, data_yaml: str, dataset_root: str,
            skip_consistency: bool = False, consistency_n: int = 200) -> dict:
    test_imgs = _load_images(os.path.join(dataset_root, "test", "images"))
    bench_imgs = _load_images(os.path.join(dataset_root, "benchmark", "images"))

    report: dict = {"ts": time.time(), "weights": weights, "dataset_root": dataset_root}
    print("[eval] 1/3 精度评估（test split）…")
    report["accuracy"] = eval_accuracy(weights, data_yaml, "test")

    print("[eval] 2/3 时延分位…")
    report["latency"] = bench_latency(cfg, weights, bench_imgs[:60] if bench_imgs else test_imgs[:60])

    if not skip_consistency:
        onnx_path = weights.replace(".pt", ".onnx")
        if os.path.exists(onnx_path):
            print(f"[eval] 3/3 三后端一致性（n={consistency_n}）…")
            report["consistency"] = eval_consistency(
                cfg, weights, onnx_path, (bench_imgs or test_imgs)[:consistency_n])
        else:
            report["consistency"] = {"error": "未找到 ONNX 权重"}
    else:
        report["consistency"] = {"skipped": True}

    os.makedirs("data/eval", exist_ok=True)
    with open("data/eval/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open("data/eval/summary.md", "w", encoding="utf-8") as f:
        f.write(render_markdown(report))
    return report


def render_markdown(r: dict) -> str:
    a = r.get("accuracy", {})
    lines = ["# 验收测量结果", "",
             f"- 权重：`{r.get('weights')}`",
             f"- 数据集：`{r.get('dataset_root')}`",
             f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r['ts']))}",
             "",
             "## AC-01 / AC-02 精度（独立测试集）", "",
             "| 指标 | 实测 | PRD 门槛 | 判定 |", "|---|---|---|---|",
             f"| mAP50 | {a.get('mAP50')} | ≥ 0.85 | {'通过' if (a.get('mAP50') or 0) >= 0.85 else '未达标'} |",
             f"| mAP50-95 | {a.get('mAP50_95')} | ≥ 0.55 | {'通过' if (a.get('mAP50_95') or 0) >= 0.55 else '未达标'} |",
             f"| Precision | {a.get('precision')} | 参考 | — |",
             f"| Recall | {a.get('recall')} | 参考 | — |",
             "",
             "### AC-05 单类 AP50", "",
             "| 类别 | AP50 | AP50-95 |", "|---|---|---|"]
    for k, v in (a.get("per_class") or {}).items():
        lines.append(f"| {k} | {v['ap50']} | {v['ap50_95']} |")

    lat = r.get("latency") or {}
    if lat:
        lines += ["", "## AC-07 单路时延（batch=1）", "",
                  "| 后端 | n | P50 | P95 | P99 | 推理 P50 |", "|---|---|---|---|---|---|"]
        for k, v in lat.items():
            lines.append(f"| {k} | {v['n']} | {v['p50_ms']} ms | {v['p95_ms']} ms | {v['p99_ms']} ms | {v['infer_p50_ms']} ms |")

    c = r.get("consistency") or {}
    if c and "error" not in c and not c.get("skipped"):
        ok_box = "通过" if c["acceptance"]["box_px_le_1"] else "超差"
        ok_conf = "通过" if c["acceptance"]["conf_le_1e-3"] else "超差"
        lines += ["", "## AC-06 三后端一致性", "",
                  f"对比对：{c['pair']} · n={c['n_images']}", "",
                  "| 项 | 实测 | 容差 | 判定 |", "|---|---|---|---|",
                  f"| 框坐标最大偏差 | {c['max_box_dev_px']} px | ≤ 1 px | {ok_box} |",
                  f"| 置信度最大偏差 | {c['max_conf_dev']} | ≤ 1e-3 | {ok_conf} |",
                  f"| 未匹配框数 | {c['unmatched_boxes']} | 0 | {'通过' if c['unmatched_boxes'] == 0 else '需排查'} |"]
    return "\n".join(lines) + "\n"
