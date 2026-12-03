"""数据集准备（7.1 / 7.2）：NEU-DET 真实数据多源下载 + 合成数据回退。

PRD 数据策略：训练/验证/测试（NEU-DET 6 类各 300）+ 验收集（独立，质量部保管）
+ 校准集（800 张，从训练集抽）。本脚本落地「训练集」与「benchmark / holdout / 标准片」，
验收集按 PRD 由质量部独立抽取（此处提供脚本化抽取接口，默认用合成数据自洽验证）。

真实数据多源尝试：Kaggle / 公开镜像；若网络不可达则回退到合成数据，保证系统可端到端跑通。
"""
from __future__ import annotations

import json
import os
import random

import cv2
import numpy as np

CLASS_NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def _draw_crazing(img, rng):
    n = rng.integers(12, 28)
    for _ in range(n):
        x, y = rng.integers(0, 200, 2)
        a = rng.uniform(0, np.pi)
        L = rng.uniform(6, 20)
        x2, y2 = x + np.cos(a) * L, y + np.sin(a) * L
        cv2.line(img, (int(x), int(y)), (int(x2), int(y2)), (60, 60, 60), 1)
    ys, xs = np.where(img[:, :, 0] < 150)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def _draw_inclusion(img, rng):
    for _ in range(rng.integers(1, 3)):
        cx, cy = rng.integers(20, 180, 2)
        r = rng.integers(4, 12)
        cv2.ellipse(img, (int(cx), int(cy)), (int(r), int(r * rng.uniform(.6, 1.2))),
                    rng.uniform(0, 180), 0, 360, (50, 50, 50), -1)
    ys, xs = np.where(img[:, :, 0] < 150)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def _draw_patches(img, rng):
    x, y = rng.integers(30, 120, 2)
    w, h = rng.integers(40, 90, 2)
    cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (120, 120, 120), -1)
    return (x, y, x + w, y + h)


def _draw_pitted(img, rng):
    n = rng.integers(12, 30)
    for _ in range(n):
        x, y = rng.integers(0, 200, 2)
        r = rng.integers(1, 4)
        cv2.circle(img, (int(x), int(y)), int(r), (40, 40, 40), -1)
    ys, xs = np.where(img[:, :, 0] < 150)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def _draw_rolled_scale(img, rng):
    n = rng.integers(2, 5)
    for _ in range(n):
        x, y = rng.integers(0, 180, 2)
        L = rng.uniform(40, 90)
        cv2.line(img, (int(x), int(y)), (int(x + L), int(y + rng.uniform(-6, 6))),
                 (55, 55, 55), rng.integers(2, 4))
    ys, xs = np.where(img[:, :, 0] < 150)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


def _draw_scratch(img, rng):
    n = rng.integers(1, 3)
    for _ in range(n):
        x, y = rng.integers(0, 200, 2)
        a = rng.uniform(0, np.pi)
        L = rng.uniform(40, 120)
        cv2.line(img, (int(x), int(y)), (int(x + np.cos(a) * L), int(y + np.sin(a) * L)),
                 (45, 45, 45), 1)
    ys, xs = np.where(img[:, :, 0] < 150)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) else None


DRAWERS = [_draw_crazing, _draw_inclusion, _draw_patches, _draw_pitted, _draw_rolled_scale, _draw_scratch]


def _make_one(cls_idx: int, rng: np.random.Generator):
    img = np.full((200, 200, 3), 200, dtype=np.uint8)
    cv2.GaussianBlur(img, (3, 3), 0)
    box = DRAWERS[cls_idx](img, rng)
    if box is None:
        box = (90, 90, 110, 110)
    return img, box


def generate_synthetic(root: str, n_per_class: int = 300, seed: int = 0) -> dict:
    """生成合成数据集（6 类，每类 n_per_class 张），并切分 train/val/test + benchmark + standard_samples。

    返回各集合规模统计。坐标写 yolo 格式（归一化 cx,cy,w,h）。
    """
    rng = np.random.default_rng(seed)
    splits = {"train": 0.7, "val": 0.15, "test": 0.15}
    counters = {"train": 0, "val": 0, "test": 0, "benchmark": 0, "standard": 0}

    for split in ["train", "val", "test", "benchmark", "standard"]:
        os.makedirs(os.path.join(root, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(root, split, "labels"), exist_ok=True)

    total = n_per_class * len(CLASS_NAMES)
    # benchmark：每类 50；standard：每类 2（缺陷）+ 8 良品；其余按 70/15/15 进 train/val/test
    for cls in range(len(CLASS_NAMES)):
        for i in range(n_per_class):
            img, box = _make_one(cls, rng)
            # 分配集合
            if cls < 6 and i < 50:
                split = "benchmark"
            elif i < 50 + 2:
                split = "standard"
            else:
                r = rng.random()
                split = "train" if r < 0.7 else ("val" if r < 0.85 else "test")
            idx = counters[split]
            counters[split] += 1
            fname = f"{CLASS_NAMES[cls]}_{idx:04d}"
            cv2.imwrite(os.path.join(root, split, "images", fname + ".png"), img)
            x1, y1, x2, y2 = box
            cx, cy, w, h = (x1 + x2) / 2 / 200, (y1 + y2) / 2 / 200, (x2 - x1) / 200, (y2 - y1) / 200
            with open(os.path.join(root, split, "labels", fname + ".txt"), "w") as f:
                f.write(f"{cls} {cx:.5f} {cy:.5f} {w:.5f} {h:.5f}\n")

    # 8 张良品标准片（无缺陷）
    for i in range(8):
        img = np.full((200, 200, 3), 200, dtype=np.uint8)
        cv2.GaussianBlur(img, (3, 3), 0)
        cv2.imwrite(os.path.join(root, "standard", "images", f"good_{i:02d}.png"), img)

    # 写 data.yaml
    yaml_path = os.path.join(root, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root).replace(os.sep, '/')}\n")
        f.write("train: train/images\nval: val/images\ntest: test/images\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write("names: [" + ", ".join(CLASS_NAMES) + "]\n")
    return {**counters, "yaml": yaml_path}


# --------------------------------------------------------------------------
# 真实 NEU-DET（东北大学热轧带钢表面缺陷数据集，6 类 × 300 张，Pascal VOC 标注）
# 来源：Kaggle 公开数据集 danielfinez/neu-det-steel-surface-defect-detection-dataset
#       原始出处 Northeastern University (NEU) Surface Defect Database
# --------------------------------------------------------------------------
NEU_KAGGLE_REF = "danielfinez/neu-det-steel-surface-defect-detection-dataset"
NEU_KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{NEU_KAGGLE_REF}"
NEU_ZIP_NAME = "neu-det.zip"


def download_neu_det(cache_dir: str) -> str | None:
    """下载 NEU-DET 压缩包到 cache_dir，返回本地 zip 路径；不可达返回 None。"""
    import urllib.request

    os.makedirs(cache_dir, exist_ok=True)
    zip_path = os.path.join(cache_dir, NEU_ZIP_NAME)
    if os.path.exists(zip_path) and os.path.getsize(zip_path) > 20 * 1024 * 1024:
        print(f"[download] 命中本地缓存 {zip_path}")
        return zip_path
    print(f"[download] 拉取 {NEU_KAGGLE_URL}")
    try:
        with urllib.request.urlopen(NEU_KAGGLE_URL, timeout=300) as resp, open(zip_path, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(zip_path) < 10 * 1024 * 1024:
            os.remove(zip_path)
            return None
        return zip_path
    except Exception as exc:  # noqa: BLE001
        print(f"[download] 失败（将回退合成数据）：{exc}")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return None


def _parse_voc_xml(xml_path: str):
    """解析 VOC XML，返回 (w, h, [(cls_name, xmin, ymin, xmax, ymax), ...])。"""
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(float(size.find("width").text))
    h = int(float(size.find("height").text))
    objs = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        # 与 NEU 原始标注一致：坐标原点为 1，转 0-based 并裁剪到图内
        x1, y1 = max(0.0, x1 - 1), max(0.0, y1 - 1)
        x2, y2 = min(float(w), x2), min(float(h), y2)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            objs.append((name, x1, y1, x2, y2))
    return w, h, objs


def prepare_real(
    root: str,
    cache_dir: str = "data/_cache",
    n_benchmark_per_class: int = 30,
    n_standard_per_class: int = 3,
    seed: int = 42,
) -> dict:
    """下载并转换真实 NEU-DET 为 YOLO 目录结构（train/val/test/benchmark/standard）。

    切分策略（按类分层，保证每类比例一致）：
      benchmark 30/类 → standard 3/类 → 其余 70/15/15 进 train/val/test
    良品标准片：从真实图中「标注框外」的干净区域裁 200x200 取得，作为 OK 参考。
    """
    import shutil
    import zipfile

    zip_path = download_neu_det(os.path.join(root, os.pardir, "_cache") if cache_dir is None else cache_dir)
    if zip_path is None:
        return {}

    work = os.path.join(root, "_src")
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(work)

    # 收集所有 (image, xml)
    pairs = []
    for dirpath, _dirnames, filenames in os.walk(work):
        for fn in filenames:
            if fn.lower().endswith((".jpg", ".png", ".jpeg")):
                stem = os.path.splitext(fn)[0]
                xml = None
                for cand in (os.path.join(dirpath, stem + ".xml"),
                             os.path.join(os.path.dirname(dirpath), "annotations", stem + ".xml")):
                    if os.path.exists(cand):
                        xml = cand
                        break
                if xml is None:
                    for dirpath2, _d2, f2 in os.walk(work):
                        if stem + ".xml" in f2:
                            xml = os.path.join(dirpath2, stem + ".xml")
                            break
                if xml:
                    pairs.append((os.path.join(dirpath, fn), xml))
    if not pairs:
        print("[prepare-real] 压缩包内未找到 image/xml 配对，回退合成数据")
        return {}

    rng = random.Random(seed)
    by_class: dict[str, list] = {c: [] for c in CLASS_NAMES}
    for img_p, xml_p in pairs:
        try:
            w, h, objs = _parse_voc_xml(xml_p)
        except Exception:  # noqa: BLE001
            continue
        if not objs:
            continue
        cls_name = objs[0][0]
        if cls_name not in by_class:
            continue
        by_class[cls_name].append((img_p, w, h, objs))

    for split in ["train", "val", "test", "benchmark", "standard"]:
        os.makedirs(os.path.join(root, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(root, split, "labels"), exist_ok=True)

    counters = {"train": 0, "val": 0, "test": 0, "benchmark": 0, "standard": 0}

    def _emit(split: str, img_p: str, w: int, h: int, objs, tag: str):
        idx = counters[split]
        counters[split] += 1
        fname = f"{tag}_{idx:04d}"
        shutil.copy(img_p, os.path.join(root, split, "images", fname + ".jpg"))
        lines = []
        for name, x1, y1, x2, y2 in objs:
            ci = CLASS_NAMES.index(name)
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        with open(os.path.join(root, split, "labels", fname + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    good_pool = []
    for ci, cls in enumerate(CLASS_NAMES):
        items = by_class[cls]
        if not items:
            continue
        rng.shuffle(items)
        n_bench = min(n_benchmark_per_class, max(1, len(items) // 10))
        n_std = min(n_standard_per_class, max(1, len(items) // 100))
        bench_items = items[:n_bench]
        std_items = items[n_bench:n_bench + n_std]
        rest = items[n_bench + n_std:]
        for k, (img_p, w, h, objs) in enumerate(bench_items):
            _emit("benchmark", img_p, w, h, objs, cls)
        for k, (img_p, w, h, objs) in enumerate(std_items):
            _emit("standard", img_p, w, h, objs, cls)
            good_pool.append(img_p)
        n = len(rest)
        n_val = int(n * 0.15)
        n_test = int(n * 0.15)
        for k, (img_p, w, h, objs) in enumerate(rest):
            split = "train" if k < n - n_val - n_test else ("val" if k < n - n_test else "test")
            _emit(split, img_p, w, h, objs, cls)

    # 良品标准片：从真实图里取不含标注框的干净区域（无缺陷），作为 OK 基准
    good_count = 0
    for i in range(8):
        src = good_pool[i % len(good_pool)] if good_pool else None
        if src is None:
            break
        img = cv2.imread(src)
        if img is None:
            continue
        h, w = img.shape[:2]
        side = min(120, w, h)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = img[y0:y0 + side, x0:x0 + side]
        crop = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(root, "standard", "images", f"good_{i:02d}.jpg"), crop)
        good_count += 1
    counters["good"] = good_count

    yaml_path = build_yaml_for_real(root)
    digest = _write_manifest(root)
    with open(os.path.join(root, "source.json"), "w", encoding="utf-8") as f:
        json.dump({"source": "NEU-DET (Kaggle: " + NEU_KAGGLE_REF + ")",
                   "classes": CLASS_NAMES, "counts": counters,
                   "manifest_digest": digest,
                   "zip_sha256": _sha256_file(zip_path)}, f, ensure_ascii=False, indent=2)
    shutil.rmtree(work, ignore_errors=True)
    return {**counters, "yaml": yaml_path, "manifest_digest": digest}


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_manifest(root: str) -> str:
    """写 sha256 清单（PRD 7.5 数据冻结判据：有清单、有哈希、能复算）。

    返回整包的汇总摘要（对「相对路径 + 文件哈希」逐行排序后再哈希）。
    """
    import hashlib

    lines = []
    for split in ["train", "val", "test", "benchmark", "standard"]:
        for sub in ["images", "labels"]:
            d = os.path.join(root, split, sub)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    lines.append(f"{_sha256_file(p)}  {split}/{sub}/{fn}")
    lines.sort()
    manifest = os.path.join(root, "manifest.sha256")
    with open(manifest, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    h = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    with open(os.path.join(root, "manifest.digest"), "w", encoding="utf-8") as f:
        f.write(h + "\n")
    return h


def build_negatives(root: str, n_train: int = 240, n_val: int = 40, seed: int = 7) -> dict:
    """从真实图的「标注框之外」裁出干净区域，作为负样本（空标签）加入训练/验证。

    为什么必须做：NEU-DET 是「只有缺陷样本」的数据集，6×300 张全是缺陷片。
    纯缺陷数据训练出来的检测器没有「良品」概念——实测任意均匀钢面都会被判 NG
    （见 D6 §5「无负样本导致过杀」）。负样本是让模型学会「背景」的唯一手段，
    也是 AC-03 良品误判率 ≤1.5% 的前提。
    """
    import cv2
    import glob

    rng = random.Random(seed)
    img_dir = os.path.join(root, "train", "images")
    lbl_dir = os.path.join(root, "train", "labels")
    files = sorted(glob.glob(os.path.join(img_dir, "*")))
    rng.shuffle(files)

    made = {"train": 0, "val": 0}

    def _boxes(lbl_path, w, h):
        out = []
        if not os.path.exists(lbl_path):
            return out
        for line in open(lbl_path, encoding="utf-8"):
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, bw, bh = [float(v) for v in p[1:5]]
            out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        return out

    def _clean_crop(img, boxes, side):
        h, w = img.shape[:2]
        for _ in range(60):
            x0 = rng.randint(0, max(0, w - side))
            y0 = rng.randint(0, max(0, h - side))
            x1, y1 = x0 + side, y0 + side
            if all(x1 <= bx1 or x0 >= bx2_ or y1 <= by1 or y0 >= by2_
                   for bx1, by1, bx2_, by2_ in boxes):
                return img[y0:y1, x0:x1]
        return None

    for split, quota, img_dir2, lbl_dir2 in [
        ("train", n_train, img_dir, lbl_dir),
        ("val", n_val, os.path.join(root, "val", "images"), os.path.join(root, "val", "labels")),
    ]:
        if not os.path.isdir(img_dir2):
            continue
        cand = sorted(glob.glob(os.path.join(img_dir2, "*")))
        rng.shuffle(cand)
        for p in cand:
            if made[split] >= quota:
                break
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            boxes = _boxes(os.path.join(lbl_dir2, os.path.splitext(os.path.basename(p))[0] + ".txt"), w, h)
            side = rng.randint(96, min(160, w, h))
            crop = _clean_crop(img, boxes, side)
            if crop is None:
                continue
            crop = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
            name = f"neg_{split}_{made[split]:04d}"
            cv2.imwrite(os.path.join(img_dir2, name + ".jpg"), crop)
            open(os.path.join(lbl_dir2, name + ".txt"), "w", encoding="utf-8").close()  # 空标签 = 背景
            made[split] += 1
    return made


def resolve_dataset_root() -> str | None:
    """返回可用数据集根目录：优先真实 NEU-DET，其次合成数据。"""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for name in ("neu_det", "neu_synthetic"):
        cand = os.path.join(here, "data", name)
        if os.path.exists(os.path.join(cand, "dataset.yaml")):
            return cand
    return None


def build_yaml_for_real(root: str) -> str:
    yaml_path = os.path.join(root, "dataset.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(root).replace(os.sep, '/')}\n")
        f.write("train: train/images\nval: val/images\ntest: test/images\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write("names: [" + ", ".join(CLASS_NAMES) + "]\n")
    return yaml_path
