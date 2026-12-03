"""检测结果存储与追溯（F-05）。

存储内容（PRD 4.5）：时间戳、工位、批次、原图路径、缺陷列表、整体判定、模型版本、
五段耗时、后端、judge_trace、像素当量 mm/px。

judge_trace 留存策略（PRD 4.5）：
  - NG / SUSPECT：100% 必存完整轨迹 + 证据图
  - OK：按 trace_ok_sample_rate（默认 1%）抽样存轨迹（哈希取模，可复现）
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time

from .models.detector import DetectionResult


class SQLiteStore:
    def __init__(self, db_path: str, evidence_dir: str, retain_ok_days: int = 7):
        self.db_path = db_path
        self.evidence_dir = evidence_dir
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        os.makedirs(evidence_dir, exist_ok=True)
        self.retain_ok_days = retain_ok_days
        self._init()

    def _init(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id TEXT UNIQUE,
                    ts REAL,
                    station TEXT,
                    batch TEXT,
                    image_path TEXT,
                    verdict TEXT,
                    defects_json TEXT,
                    suspects_json TEXT,
                    timings_json TEXT,
                    model_version TEXT,
                    backend TEXT,
                    input_size INT,
                    mm_per_px REAL,
                    trace_available INT,
                    judge_trace_json TEXT,
                    evidence_path TEXT,
                    human_verdict TEXT,
                    human_by TEXT,
                    human_ts REAL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ts ON detections(ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_verdict ON detections(verdict)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_model ON detections(model_version)")

    @staticmethod
    def _sample_ok(image_id: str, rate: float) -> bool:
        h = int(hashlib.sha256(image_id.encode()).hexdigest(), 16)
        return (h % 1000) < int(rate * 1000)

    def insert(self, result: DetectionResult, image: "object" = None,
               station: str = None, batch: str = None, mm_per_px: float = None,
               ok_sample_rate: float = 0.01) -> dict:
        """写入一条判定记录。返回写入摘要（含 trace_available / evidence_path）。"""
        verdict = result.verdict
        store_full_trace = verdict in ("NG", "SUSPECT") or self._sample_ok(result.image_id, ok_sample_rate)

        evidence_path = None
        if image is not None and verdict in ("NG", "SUSPECT", "OK"):
            if verdict in ("NG", "SUSPECT") or self._sample_ok(result.image_id, ok_sample_rate):
                evidence_path = self._save_evidence(image, result.image_id)

        trace_json = json.dumps(result.judge_trace, ensure_ascii=False) if store_full_trace else None
        row = (
            result.image_id, time.time(), station, batch,
            None, verdict,
            json.dumps(result.defects, ensure_ascii=False),
            json.dumps(result.suspects, ensure_ascii=False),
            json.dumps(result.timings_ms, ensure_ascii=False),
            result.model_version, result.backend, result.input_size,
            mm_per_px, 1 if store_full_trace else 0,
            trace_json, evidence_path, None, None, None,
        )
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO detections
                   (image_id,ts,station,batch,image_path,verdict,defects_json,suspects_json,
                    timings_json,model_version,backend,input_size,mm_per_px,trace_available,
                    judge_trace_json,evidence_path,human_verdict,human_by,human_ts)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                row,
            )
        return {"image_id": result.image_id, "trace_available": store_full_trace,
                "evidence_path": evidence_path, "verdict": verdict}

    def _save_evidence(self, image, image_id: str) -> str:
        import cv2
        os.makedirs(self.evidence_dir, exist_ok=True)
        path = os.path.join(self.evidence_dir, f"{image_id}.png")
        bgr = image if image.ndim == 3 and image.shape[2] == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(path, bgr)
        return path

    def get_trace(self, image_id: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT trace_available, judge_trace_json, verdict, model_version FROM detections WHERE image_id=?",
                (image_id,))
            row = cur.fetchone()
        if row is None:
            return {"trace_available": False, "reason": "not_found"}
        if not row["trace_available"]:
            return {"trace_available": False, "reason": "not_sampled",
                    "verdict": row["verdict"], "model_version": row["model_version"]}
        return {"trace_available": True, "judge_trace": json.loads(row["judge_trace_json"])}

    def query(self, limit: int = 100, verdict: str = None, model_version: str = None,
              since: float = None, until: float = None) -> list[dict]:
        sql = "SELECT * FROM detections WHERE 1=1"
        args = []
        if verdict:
            sql += " AND verdict=?"
            args.append(verdict)
        if model_version:
            sql += " AND model_version=?"
            args.append(model_version)
        if since is not None:
            sql += " AND ts>=?"
            args.append(since)
        if until is not None:
            sql += " AND ts<=?"
            args.append(until)
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(limit)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, args).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def review_queue(self, limit: int = 200) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT image_id,ts,verdict,suspects_json,model_version,evidence_path "
                "FROM detections WHERE verdict='SUSPECT' ORDER BY ts DESC LIMIT ?",
                (limit,)).fetchall()
        out = []
        for r in rows:
            out.append({
                "image_id": r["image_id"], "ts": r["ts"], "verdict": r["verdict"],
                "suspects": json.loads(r["suspects_json"] or "[]"),
                "model_version": r["model_version"], "evidence_path": r["evidence_path"],
            })
        return out

    def adjudicate(self, image_id: str, human_verdict: str, human_by: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE detections SET human_verdict=?, human_by=?, human_ts=? WHERE image_id=?",
                (human_verdict, human_by, time.time(), image_id))
            return cur.rowcount > 0

    def stats(self) -> dict:
        """看板统计（F-06）：合格率、缺陷类型分布、判定分布、平均时延、模型版本分布、丢弃原因分布。"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            total = conn.execute("SELECT COUNT(*) c FROM detections").fetchone()["c"]
            by_verdict = dict(conn.execute(
                "SELECT verdict, COUNT(*) c FROM detections GROUP BY verdict").fetchall())
            by_model = dict(conn.execute(
                "SELECT model_version, COUNT(*) c FROM detections GROUP BY model_version").fetchall())
            avg_t = conn.execute(
                "SELECT AVG(json_extract(timings_json,'$.inference_ms')) a FROM detections").fetchone()["a"]
            # 缺陷类型分布
            cls_dist = {}
            drop_reasons = {}
            for r in conn.execute("SELECT defects_json, judge_trace_json, suspects_json FROM detections"):
                for d in json.loads(r["defects_json"] or "[]"):
                    cls_dist[d.get("cls", "?")] = cls_dist.get(d.get("cls", "?"), 0) + 1
                for d in json.loads(r["suspects_json"] or "[]"):
                    cls_dist["SUSPECT:" + d.get("cls", "?")] = cls_dist.get("SUSPECT:" + d.get("cls", "?"), 0) + 1
                if r["judge_trace_json"]:
                    jt = json.loads(r["judge_trace_json"])
                    for dr in jt.get("dropped_at_area", []):
                        drop_reasons.setdefault(dr.get("cls", "?"), 0)
                        drop_reasons[dr.get("cls", "?")] += 1
        ok = by_verdict.get("OK", 0)
        ng = by_verdict.get("NG", 0)
        sus = by_verdict.get("SUSPECT", 0)
        # 推理时延分位（P50/P95/P99）——产线验收关注长尾，不只看均值
        with sqlite3.connect(self.db_path) as conn:
            lat = [r[0] for r in conn.execute(
                "SELECT json_extract(timings_json,'$.inference_ms') FROM detections "
                "WHERE json_extract(timings_json,'$.inference_ms') IS NOT NULL").fetchall()
                if r[0] is not None]
            active = conn.execute(
                "SELECT model_version FROM detections ORDER BY ts DESC LIMIT 1").fetchone()
            backend = conn.execute(
                "SELECT backend FROM detections WHERE backend IS NOT NULL ORDER BY ts DESC LIMIT 1").fetchone()

        def _pct(p):
            if not lat:
                return 0.0
            s = sorted(lat)
            k = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
            return round(s[k], 3)

        return {
            "total": total,
            "by_verdict": by_verdict,
            "pass_rate": round(ok / total, 4) if total else 0.0,
            "ng": ng, "suspect": sus,
            "class_distribution": cls_dist,
            "drop_reason_distribution": drop_reasons,
            "model_versions": by_model,
            "avg_inference_ms": round(avg_t, 3) if avg_t else 0.0,
            "p50_inference_ms": _pct(0.50),
            "p95_inference_ms": _pct(0.95),
            "p99_inference_ms": _pct(0.99),
            "active_model": active[0] if active else None,
            "backend": backend[0] if backend else None,
        }

    @staticmethod
    def _row_to_dict(r: sqlite3.Row) -> dict:
        return {
            "image_id": r["image_id"], "ts": r["ts"], "station": r["station"],
            "batch": r["batch"], "verdict": r["verdict"],
            "defects": json.loads(r["defects_json"] or "[]"),
            "suspects": json.loads(r["suspects_json"] or "[]"),
            "timings": json.loads(r["timings_json"] or "{}"),
            "model_version": r["model_version"], "backend": r["backend"],
            "input_size": r["input_size"], "mm_per_px": r["mm_per_px"],
            "trace_available": bool(r["trace_available"]), "evidence_path": r["evidence_path"],
            "human_verdict": r["human_verdict"],
        }
