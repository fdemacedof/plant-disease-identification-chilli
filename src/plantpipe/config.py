"""Configuração de treino (``configs/train/<nome>.yaml``) com valores padrão e overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from plantpipe.i18n import PlantpipeError

DEFAULTS: dict[str, Any] = {
    "name": None,
    "dataset": None,
    "dataset_spec": None,
    "seed": 42,
    "deterministic": False,
    "output_dir": "runs",
    "evaluate_after_training": True,
    "model": {
        "backbone": "mobilenet_v2",
        "weights": "imagenet",
        "image_size": 224,
        "dropout": 0.2,
    },
    "preprocessing": {
        # Corta imagens com canal alfa no retângulo do objeto antes de redimensionar
        "crop_to_alpha": False,
    },
    "augmentation": {
        "flip": "horizontal_and_vertical",
        "rotation": 0.2,
        "zoom": 0.2,
        "contrast": 0.0,
        "brightness": 0.0,
    },
    "training": {
        "batch_size": 32,
        "class_weights": "balanced",
        "mixed_precision": True,
        "early_stopping": {"monitor": "val_loss", "patience": 5},
        "stages": [
            {"name": "head", "epochs": 15, "learning_rate": 1.0e-3, "trainable_from": None},
            {"name": "fine_tune", "epochs": 25, "learning_rate": 1.0e-5, "trainable_from": 100},
        ],
    },
    "tracking": {"mlflow": False, "mlflow_uri": "sqlite:///mlflow.db"},
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: dict[str, Any], assignment: str) -> None:
    """Aplica ``chave.aninhada=valor`` (valor interpretado como YAML)."""
    if "=" not in assignment:
        raise PlantpipeError("invalid_override", value=assignment)
    key, raw = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = cfg
    for part in parts[:-1]:
        if not isinstance(node.get(part), dict):
            raise PlantpipeError("invalid_override", value=assignment)
        node = node[part]
    node[parts[-1]] = yaml.safe_load(raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise PlantpipeError("file_not_found", path=path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise PlantpipeError("invalid_yaml", path=path, detail=exc) from exc
    cfg = _merge(DEFAULTS, raw)
    for item in overrides or []:
        apply_override(cfg, item)
    for key in ("name", "dataset"):
        if not cfg.get(key):
            raise PlantpipeError("invalid_yaml", path=path, detail=f"'{key}' obrigatório/required")
    stages = cfg["training"]["stages"]
    if not stages or any(int(s.get("epochs", 0)) < 0 for s in stages):
        raise PlantpipeError("invalid_yaml", path=path, detail="training.stages")
    if cfg["training"]["class_weights"] not in (None, "none", "balanced"):
        raise PlantpipeError("invalid_yaml", path=path, detail="training.class_weights")
    return cfg
