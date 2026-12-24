"""Rastreamento de experimentos.

A pasta da execução (``runs/<nome>/<carimbo>/``) é sempre a fonte da verdade.
O MLflow (opcional) recebe uma cópia: parâmetros, métricas por época e artefatos.
"""

from __future__ import annotations

import json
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
        self.run_id = self.mlflow.active_run().info.run_id
        self.uri = self.mlflow.get_tracking_uri()

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def finish(self, run_dir: Path, status: str = "FINISHED") -> None:
        # Permite que "plantpipe evaluate" registre métricas nesta mesma execução depois
        (run_dir / MLFLOW_RUN_FILE).write_text(
            json.dumps({"tracking_uri": self.uri, "run_id": self.run_id}, indent=2),
            encoding="utf-8",
        )
        self.mlflow.log_artifacts(str(run_dir))
        self.mlflow.end_run(status=status)


MLFLOW_RUN_FILE = "mlflow_run.json"


def log_to_existing_run(
    run_dir: Path, metrics: dict[str, float], artifacts: Path | None = None
) -> bool:
    """Registra métricas/artefatos na execução do MLflow ligada a ``run_dir``, se houver."""
    info_path = run_dir / MLFLOW_RUN_FILE
    if not info_path.is_file():
        return False
    try:
        import mlflow
    except ImportError:
        return False
    info = json.loads(info_path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(info["tracking_uri"])
    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_metrics(metrics)
        if artifacts is not None:
            mlflow.log_artifacts(str(artifacts), artifact_path=f"eval/{artifacts.name}")
    return True


def make_tracker(cfg: dict[str, Any]) -> Tracker:
    tcfg = cfg.get("tracking") or {}
    if tcfg.get("mlflow"):
        return MlflowTracker(tcfg.get("mlflow_uri", "sqlite:///mlflow.db"))
    return Tracker()
