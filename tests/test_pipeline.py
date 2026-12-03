"""核心流水线单元测试：判定链 / NMS / letterbox 反算。"""
import numpy as np
import pytest

from src.config import load_config
from src.pipeline.judge import judge, VERDICT_NG, VERDICT_OK, VERDICT_SUSPECT
from src.pipeline.postprocess import decode_yolov8, inverse_letterbox, nms, area_of
from src.pipeline.preprocess import preprocess
import cv2


@pytest.fixture
def cfg():
    return load_config()


def test_judge_ng_with_area_filter(cfg):
    boxes = np.array([
        [10, 10, 40, 40, 0, 0.52],     # crazing, area 900 -> 判定
        [100, 100, 106, 103, 1, 0.52],  # inclusion, area 18 -> 面积过滤丢弃
    ], dtype=np.float32)
    res = judge(boxes, cfg, "T1", "v1.1.0")
    assert res["verdict"] == VERDICT_NG
    assert len(res["defects"]) == 1
    assert res["judge_trace"]["dropped_at_area"]


def test_judge_suspect_band(cfg):
    # 分数落在 [conf, judge) 之间 -> 疑似
    boxes = np.array([[10, 10, 40, 40, 0, 0.35]], dtype=np.float32)  # 0.35 在 0.25~0.45
    res = judge(boxes, cfg, "T2", "v1.1.0")
    assert res["verdict"] == VERDICT_SUSPECT
    assert len(res["suspects"]) == 1


def test_judge_ok(cfg):
    boxes = np.zeros((0, 6), dtype=np.float32)
    res = judge(boxes, cfg, "T3", "v1.1.0")
    assert res["verdict"] == VERDICT_OK


def test_judge_merge_area_recheck(cfg):
    # 两个同类小框（IoU>0.3）应合并为一个；合并后面积达标 -> 最终框
    boxes = np.array([
        [10, 10, 30, 30, 2, 0.6],
        [12, 12, 32, 32, 2, 0.55],
    ], dtype=np.float32)
    res = judge(boxes, cfg, "T4", "v1.1.0")
    assert res["verdict"] == VERDICT_NG
    # 合并后应为 1 个框
    assert len(res["defects"]) == 1
    assert len(res["judge_trace"]["merged_groups"]) == 1


def test_decode_yolov8_shape(cfg):
    # 构造 raw [1, 4+6, 3]
    raw = np.zeros((1, 10, 3), dtype=np.float32)
    raw[0, 0, 0] = 100; raw[0, 1, 0] = 100; raw[0, 2, 0] = 40; raw[0, 3, 0] = 40  # cx,cy,w,h
    raw[0, 4, 0] = 5.0  # crazing logit
    raw[0, 0, 1] = 300; raw[0, 1, 1] = 300; raw[0, 2, 1] = 20; raw[0, 3, 1] = 20
    raw[0, 5, 1] = 5.0  # inclusion logit
    raw[0, 4:, 2] = -10.0  # 第三锚点负 logits -> 被置信度初筛丢弃
    dec = decode_yolov8(raw)
    assert dec.shape[0] == 2
    assert dec[0, 4] == 0  # crazing


def test_letterbox_inverse_roundtrip(cfg):
    img = (np.random.rand(200, 350, 3) * 255).astype(np.uint8)
    inp, meta = preprocess(img, cfg.preprocess)
    # 构造 640 系框，反算回原图
    boxes = np.array([[50, 50, 150, 150, 0, 0.9]], dtype=np.float32)
    back = inverse_letterbox(boxes, meta)
    # 反算回原图应大致落在 [0,350]x[0,200]
    assert back[0, 0] >= -1 and back[0, 2] <= 351
    assert back[0, 1] >= -1 and back[0, 3] <= 201


def test_nms_suppresses_overlap(cfg):
    boxes = np.array([
        [10, 10, 50, 50, 0, 0.9],
        [12, 12, 52, 52, 0, 0.8],
    ], dtype=np.float32)
    keep = nms(boxes, 0.45)
    assert len(keep) == 1
    assert area_of(boxes).tolist() == [1600, 1600]
