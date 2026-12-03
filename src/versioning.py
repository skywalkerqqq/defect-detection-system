"""模型版本管理与回滚（F-13）：让模型切换成为可逆操作。

功能（PRD 4.13）：
  - 版本清单：版本号、训练数据集版本、训练配置、评估指标、上线时间、上线人
  - 一键回滚：切换窗口 ≤ 1s；回滚后已判定结果打标 verdict_by_version
  - 版本与数据集绑定（指向冻结快照，不指向「当前训练目录」）
  - 回滚不影响已有证据（evidence 图与 judge_trace 不变）
"""
from __future__ import annotations

import json
import os
import time


class ModelRegistry:
    def __init__(self, registry_path: str = "data/models/registry.json"):
        self.registry_path = registry_path
        os.makedirs(os.path.dirname(registry_path), exist_ok=True)
        self.data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"versions": {}, "active": None, "history": []}

    def _reload_if_changed(self):
        """服务进程长驻，外部（CLI/其他进程）可能已注册新版本——每次读操作前重读。"""
        mtime = os.path.getmtime(self.registry_path) if os.path.exists(self.registry_path) else 0
        if mtime != getattr(self, "_mtime", -1):
            self.data = self._load()
            self._mtime = mtime

    def _save(self):
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        self._mtime = os.path.getmtime(self.registry_path) if os.path.exists(self.registry_path) else 0

    def register(self, version: str, weights: str, dataset_version: str,
                 metrics: dict, trained_by: str = "auto", config: dict = None) -> None:
        self.data["versions"][version] = {
            "version": version,
            "weights": weights,
            "dataset_version": dataset_version,
            "metrics": metrics,
            "trained_by": trained_by,
            "config": config or {},
            "registered_at": time.time(),
        }
        self._save()

    def list_versions(self) -> list[dict]:
        self._reload_if_changed()
        return [v for v in self.data["versions"].values()]

    def get_active(self) -> str | None:
        self._reload_if_changed()
        return self.data.get("active")

    def get_weights(self, version: str) -> str:
        return self.data["versions"][version]["weights"]

    def switch(self, version: str, by: str = "api") -> dict:
        """切换当前激活版本。返回切换信息（供 Detector 重新加载）。"""
        if version not in self.data["versions"]:
            raise KeyError(f"未知版本: {version}")
        prev = self.data.get("active")
        self.data["active"] = version
        self.data["history"].append({
            "action": "switch", "from": prev, "to": version,
            "ts": time.time(), "by": by,
        })
        self._save()
        return {"from": prev, "to": version}

    def rollback(self, version: str, by: str = "api") -> dict:
        """回滚到指定历史版本（通常是最新切换之前的版本）。"""
        prev = self.data.get("active")
        info = self.switch(version, by)
        info["action"] = "rollback"
        info["from"] = prev
        return info
