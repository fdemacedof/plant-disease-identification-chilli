"""Rastreamento de experimentos.

A pasta da execução (``runs/<nome>/<carimbo>/``) é sempre a fonte da verdade.
O MLflow (opcional) recebe uma cópia: parâmetros, métricas por época e artefatos.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from plantpipe.i18n import PlantpipeError


def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            for i, item in enumerate(value):
                out.update(flatten(item, f"{name}.{i}."))
        else:
            out[name] = str(value)
    return out


class Tracker:
    def start(self, name: str, run_name: str, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int) -> None: ...
    def finish(self, run_dir: Path, status: str = "FINISHED") -> None: ...


class MlflowTracker(Tracker):
    def __init__(self, uri: str) -> None:
        try:
            import mlflow
        except ImportError as exc:
            raise PlantpipeError("mlflow_missing") from exc
        self.mlflow = mlflow
        mlflow.set_tracking_uri(uri)

    def start(self, name: str, run_name: str, params: dict[str, Any]) -> None:
        self.mlflow.set_experiment(name)
        self.mlflow.start_run(run_name=run_name)
        self.mlflow.log_params(flatten(params))

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def finish(self, run_dir: Path, status: str = "FINISHED") -> None:
        for item in sorted(run_dir.iterdir()):
            if item.is_file():
                self.mlflow.log_artifact(str(item))
        self.mlflow.end_run(status=status)


def make_tracker(cfg: dict[str, Any]) -> Tracker:
    tcfg = cfg.get("tracking") or {}
    if tcfg.get("mlflow"):
        return MlflowTracker(tcfg.get("mlflow_uri", "sqlite:///mlflow.db"))
    return Tracker()
