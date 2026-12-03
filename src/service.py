"""检测服务（6.4）：HTTP 接口契约落地。

接口清单（对齐 PRD 6.4）：
  POST /v1/detect                  图像检测（含阈值覆盖、幂等 image_id）
  POST /v1/model/switch            切换模型版本（窗口 ≤ 1s）
  POST /v1/model/rollback          回滚模型版本（V1.1 新增）
  GET  /v1/model/versions          版本清单
  POST /v1/verify/standard-samples 触发标准片校验
  GET  /v1/verify/status           查询锁定状态
  GET  /v1/trace/{image_id}        单件判定轨迹
  GET  /v1/stats                   看板统计
  GET  /v1/review/queue           复核队列（SUSPECT）
  POST /v1/review/adjudicate      人工裁定
  GET  /v1/drift/run               漂移监控重跑
  GET  /v1/alerts                 自检告警
  GET  /v1/health                 健康检查
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import load_config
from .models.backends import build_backend
from .models.detector import Detector
from .quantize import export_onnx
from .storage import SQLiteStore
from .selfcheck import SelfChecker
from .verify import StandardSampleVerifier
from .versioning import ModelRegistry
from .drift import DriftMonitor


class ServiceState:
    def __init__(self, cfg):
        self.cfg = cfg
        self.registry = ModelRegistry("data/models/registry.json")
        active = self.registry.get_active()
        if active:
            weights = self.registry.get_weights(active)
        else:
            weights, active = cfg.model.weights, None
        self.detector = Detector(cfg, weights=weights, model_version=active)
        self.store = SQLiteStore(cfg.storage.db, cfg.storage.evidence_dir, cfg.storage.retain_ok_days)
        self.selfcheck = SelfChecker(cfg.selfcheck)
        self.verifier = StandardSampleVerifier(self.detector, cfg.verify.standard_samples_dir,
                                                cfg.verify.fail_threshold)
        self.drift = DriftMonitor(cfg.drift.benchmark_dir, map_drop_alert_pt=cfg.drift.map_drop_alert_pt,
                                  per_class_drop_alert_pt=cfg.drift.per_class_drop_alert_pt)

    def reload_detector(self, weights: str, version: str | None = None):
        backend = build_backend(self.cfg, weights)
        self.detector = Detector(self.cfg, weights=weights, backend=backend, model_version=version)
        self.verifier.detector = self.detector


def create_app(cfg_path: str | None = None) -> FastAPI:
    cfg = load_config(cfg_path)
    state = ServiceState(cfg)
    app = FastAPI(title="工业缺陷检测视觉系统 V1.1", version="1.1.0")

    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.svc = state

    @app.get("/v1/health")
    def health():
        return {"status": "ok", "model_version": state.detector.model_version,
                "backend": state.detector.backend.name, "locked": state.verifier.locked}

    @app.post("/v1/detect")
    def detect(image: UploadFile = File(...), station: str = Form(None),
               batch: str = Form(None), image_id: str = Form(None),
               judge_threshold: float = Form(None), conf_threshold: float = Form(None)):
        if state.verifier.locked:
            raise HTTPException(status_code=423, detail="服务已锁定（标准片校验未通过），禁止生产")
        data = image.file.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="图像解码失败 (E1001)")
        if image_id is None:
            image_id = f"{int(time.time()*1000)}-{hash(data) & 0xffff}"

        # 阈值覆盖（现场临时调整，不重新发版）
        saved_jt, saved_ct = None, None
        if judge_threshold is not None:
            saved_jt = state.cfg.model.judge_threshold
            state.cfg.model.judge_threshold = judge_threshold
        if conf_threshold is not None:
            saved_ct = state.cfg.model.conf_threshold
            state.cfg.model.conf_threshold = conf_threshold
        try:
            result = state.detector.detect(img, image_id=image_id,
                                            overrides={"station": station, "batch": batch})
        finally:
            if saved_jt is not None:
                state.cfg.model.judge_threshold = saved_jt
            if saved_ct is not None:
                state.cfg.model.conf_threshold = saved_ct

        insert_info = state.store.insert(result, image=img, station=station, batch=batch,
                                          mm_per_px=state.cfg.calib.get("mm_per_px"),
                                          ok_sample_rate=state.cfg.judge.trace_ok_sample_rate)
        alerts = state.selfcheck.update(img, result)
        return {
            "image_id": result.image_id,
            "verdict": result.verdict,
            "defects": result.defects,
            "suspects": result.suspects,
            "summary": result.summary,
            "timings_ms": result.timings_ms,
            "model_version": result.model_version,
            "backend": result.backend,
            "trace_available": insert_info["trace_available"],
            "evidence_path": insert_info["evidence_path"],
            "selfcheck_alerts": [a["msg"] for a in alerts],
        }

    @app.get("/v1/trace/{image_id}")
    def trace(image_id: str):
        return state.store.get_trace(image_id)

    @app.get("/v1/detections")
    def detections(limit: int = 100, verdict: str = None, model_version: str = None):
        return state.store.query(limit=limit, verdict=verdict, model_version=model_version)

    @app.get("/v1/evidence/{image_id}")
    def evidence(image_id: str):
        from fastapi.responses import FileResponse
        row = state.store.get_trace(image_id)
        # 证据路径从查询取得
        import sqlite3
        with sqlite3.connect(state.store.db_path) as conn:
            conn.row_factory = sqlite3.Row
            r = conn.execute("SELECT evidence_path FROM detections WHERE image_id=?",
                             (image_id,)).fetchone()
        if r is None or not r["evidence_path"] or not Path(r["evidence_path"]).exists():
            raise HTTPException(status_code=404, detail="证据图不存在")
        return FileResponse(r["evidence_path"])

    @app.get("/v1/stats")
    def stats():
        return state.store.stats()

    @app.get("/v1/review/queue")
    def review_queue(limit: int = 200):
        return state.store.review_queue(limit=limit)

    @app.post("/v1/review/adjudicate")
    def adjudicate(payload: dict):
        ok = state.store.adjudicate(payload["image_id"], payload["verdict"], payload.get("by", "unknown"))
        if not ok:
            raise HTTPException(status_code=404, detail="image_id 不存在")
        return {"ok": True}

    @app.get("/v1/model/versions")
    def versions():
        return {"active": state.registry.get_active(), "versions": state.registry.list_versions()}

    @app.post("/v1/model/switch")
    def switch(payload: dict):
        info = state.registry.switch(payload["version"], by=payload.get("by", "api"))
        try:
            weights = state.registry.get_weights(payload["version"])
            onnx = weights.replace(".pt", ".onnx")
            if not Path(onnx).exists():
                try:
                    export_onnx(weights, onnx)
                except Exception:
                    pass
            state.reload_detector(weights, version=payload["version"])
        except Exception as e:
            raise HTTPException(status_code=409, detail=f"切换后加载失败: {e}")
        return info

    @app.post("/v1/model/rollback")
    def rollback(payload: dict):
        info = state.registry.rollback(payload["version"], by=payload.get("by", "api"))
        try:
            weights = state.registry.get_weights(payload["version"])
            state.reload_detector(weights, version=payload["version"])
        except Exception as e:
            raise HTTPException(status_code=409, detail=f"回滚后加载失败: {e}")
        return info

    @app.post("/v1/verify/standard-samples")
    def verify():
        report = state.verifier.run()
        return report

    @app.get("/v1/verify/status")
    def verify_status():
        return {"locked": state.verifier.locked, "last_report": state.verifier.last_report}

    @app.get("/v1/alerts")
    def alerts():
        return {"alerts": state.selfcheck.alerts[-50:]}

    @app.get("/v1/drift/run")
    def drift_run():
        return state.drift.run(state.detector)

    # 静态前端（看板 / 复核工作台）
    web_dir = Path(__file__).resolve().parent.parent / "web"
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
