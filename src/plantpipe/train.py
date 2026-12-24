"""Treinamento em estágios (cabeça → fine-tuning) com checkpoint do melhor modelo.

Cada execução gera ``<output_dir>/<nome>/<AAAAMMDD-HHMMSS>/`` com:
- ``config.yaml``: configuração completa usada (padrões + arquivo + overrides)
- ``environment.json``: versões, GPU e commit do git
- ``history.csv``: métricas por época (com o estágio de cada época)
- ``model.keras``: melhor modelo (menor ``val_loss`` entre todos os estágios), em float32
- ``model_card.json``: contrato de entrada/saída, classes e metadados para integração
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from plantpipe import __version__, progress
from plantpipe.i18n import say, t, warn
from plantpipe.registry import load_registry


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _environment(tf: Any, keras: Any) -> dict[str, Any]:
    import numpy as np

    gpus = []
    for dev in tf.config.list_physical_devices("GPU"):
        details = tf.config.experimental.get_device_details(dev)
        gpus.append(details.get("device_name", dev.name))
    return {
        "plantpipe": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "gpus": gpus,
        "git": _git_info(),
    }


def enable_gpu_memory_growth(tf: Any) -> None:
    """Aloca memória da GPU sob demanda. Só é possível antes de o TensorFlow inicializar
    a GPU; se já foi inicializada (ex.: notebook que já fez predições), mantém como está."""
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def _setup_tensorflow(cfg: dict[str, Any]) -> tuple[Any, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    import tensorflow as tf

    enable_gpu_memory_growth(tf)
    keras.utils.set_random_seed(int(cfg["seed"]))
    if cfg.get("deterministic"):
        tf.config.experimental.enable_op_determinism()
    use_mixed = cfg["training"]["mixed_precision"] and tf.config.list_physical_devices("GPU")
    keras.mixed_precision.set_global_policy("mixed_float16" if use_mixed else "float32")
    return tf, keras


def build_model_card(
    cfg: dict[str, Any],
    dataset: Any,
    metrics: dict[str, Any],
    env: dict[str, Any],
) -> dict[str, Any]:
    meta = dataset.meta
    registry_path = (dataset.path / meta["registry"]["path"]).resolve()
    registry = load_registry(registry_path)
    if registry.sha256 != meta["registry"]["sha256"]:
        warn("registry_changed", path=registry_path)
    task = registry.task(meta["task"])
    size = int(cfg["model"]["image_size"])
    return {
        "schema_version": 1,
        "name": cfg["name"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": {"id": task.name, "description": task.description},
        "species": registry.species,
        "classes": [
            {"index": i, **task.get(cid).to_card()} for i, cid in enumerate(dataset.classes)
        ],
        "input": {
            "shape": [size, size, 3],
            "dtype": "float32",
            "color": "RGB",
            "value_range": [0, 255],
            "resize": "bilinear, sem preservar proporção / bilinear, aspect ratio not preserved",
            "exif_orientation": "não aplicada / not applied",
            "crop_to_alpha": bool(cfg["preprocessing"]["crop_to_alpha"]),
            "normalization": "incluída no modelo / included in the model",
        },
        "output": {
            "type": "softmax",
            "shape": [len(dataset.classes)],
            "note": "índice i corresponde a classes[i] / index i maps to classes[i]",
        },
        "model": {"backbone": cfg["model"]["backbone"], "weights": cfg["model"]["weights"]},
        "training": {
            "dataset": meta["name"],
            "manifest_sha256": meta["manifest_sha256"],
            "registry_sha256": meta["registry"]["sha256"],
            "counts": meta["counts"],
            "seed": cfg["seed"],
        },
        "metrics": metrics,
        "environment": {k: env[k] for k in ("plantpipe", "tensorflow", "keras", "git")},
        "licenses": {
            "code": "Apache-2.0",
            "pretrained_weights": (
                "ImageNet: uso restrito a pesquisa não comercial / "
                "ImageNet terms: non-commercial research use"
                if cfg["model"]["weights"] == "imagenet"
                else None
            ),
            "data": "Ver/see README (CC BY 4.0, atribuição obrigatória / attribution required)",
        },
    }


def train(cfg: dict[str, Any]) -> Path:
    tf, keras = _setup_tensorflow(cfg)
    from plantpipe.data import PreparedDataset
    from plantpipe.model import build_model, set_trainable_from
    from plantpipe.tracking import make_tracker

    dataset = PreparedDataset(cfg["dataset"])
    tcfg = cfg["training"]
    size, batch, seed = int(cfg["model"]["image_size"]), int(tcfg["batch_size"]), int(cfg["seed"])
    crop = bool(cfg["preprocessing"]["crop_to_alpha"])
    train_ds = dataset.tf_dataset("train", size, batch, shuffle=True, seed=seed, crop_alpha=crop)
    val_ds = dataset.tf_dataset("val", size, batch, shuffle=False, seed=seed, crop_alpha=crop)

    t_start = time.perf_counter()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg["output_dir"]) / cfg["name"] / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    env = _environment(tf, keras)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    say("train_start", name=cfg["name"], run_dir=run_dir, gpus=", ".join(env["gpus"]) or "CPU")

    model, backbone = build_model(cfg, len(dataset.classes))
    class_weight = dataset.class_weights() if tcfg["class_weights"] == "balanced" else None

    tracker = make_tracker(cfg)
    tracker.start(cfg["name"], stamp, cfg)

    checkpoint = run_dir / "best.weights.h5"
    es_cfg = tcfg["early_stopping"]
    monitor = es_cfg.get("monitor", "val_loss")
    mode = "min" if "loss" in monitor else "max"
    best_value: float | None = None
    best_epoch: int | None = None
    epoch_offset = 0
    history_rows: list[dict[str, Any]] = []

    planned = sum(int(s["epochs"]) for s in tcfg["stages"])
    overall = progress.bar(planned, t("progress_epochs"), unit="ep")

    class _Recorder(keras.callbacks.Callback):
        """Guarda o histórico, envia ao rastreador e mostra o progresso (com ETA)."""

        def __init__(self, stage: str) -> None:
            super().__init__()
            self.stage = stage
            self.batches = None

        def on_epoch_begin(self, epoch: int, logs: dict[str, float] | None = None) -> None:
            self.t0 = time.perf_counter()
            self.batches = progress.bar(
                self.params.get("steps"), t("progress_batches", epoch=epoch + 1), leave=False
            )

        def on_train_batch_end(self, batch: int, logs: dict[str, float] | None = None) -> None:
            self.batches.update(1)
            if logs and "loss" in logs:
                self.batches.set_postfix(loss=f"{float(logs['loss']):.3f}", refresh=False)

        def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
            self.batches.close()
            logs = {k: float(v) for k, v in (logs or {}).items()}
            seconds = round(time.perf_counter() - self.t0, 2)
            history_rows.append(
                {"epoch": epoch + 1, "stage": self.stage, **logs, "seconds": seconds}
            )
            tracker.log_metrics(logs, step=epoch + 1)
            overall.update(1)
            overall.set_postfix(
                stage=self.stage,
                val_acc=f"{logs.get('val_accuracy', 0):.3f}",
                val_loss=f"{logs.get('val_loss', 0):.3f}",
            )
            if overall.disable:  # sem terminal: uma linha por época
                say(
                    "train_epoch",
                    epoch=epoch + 1,
                    total=planned,
                    stage=self.stage,
                    acc=f"{logs.get('accuracy', 0):.3f}",
                    val_acc=f"{logs.get('val_accuracy', 0):.3f}",
                    val_loss=f"{logs.get('val_loss', 0):.3f}",
                )

    status = "FAILED"
    try:
        for stage in tcfg["stages"]:
            epochs = int(stage["epochs"])
            if epochs == 0:
                continue
            set_trainable_from(backbone, stage.get("trainable_from"))
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=float(stage["learning_rate"])),
                loss=keras.losses.SparseCategoricalCrossentropy(),
                metrics=["accuracy"],
            )
            n_trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
            say(
                "train_stage",
                stage=stage["name"],
                epochs=epochs,
                lr=stage["learning_rate"],
                params=n_trainable,
            )
            callbacks = [
                keras.callbacks.ModelCheckpoint(
                    str(checkpoint),
                    monitor=monitor,
                    mode=mode,
                    save_best_only=True,
                    save_weights_only=True,
                    initial_value_threshold=best_value,
                ),
                keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    mode=mode,
                    patience=int(es_cfg.get("patience", 5)),
                    restore_best_weights=True,
                ),
                _Recorder(stage["name"]),
            ]
            hist = model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=epoch_offset,
                epochs=epoch_offset + epochs,
                class_weight=class_weight,
                callbacks=callbacks,
                shuffle=False,  # o embaralhamento já ocorre no tf.data
                verbose=0,
            )
            values = hist.history[monitor]
            stage_best = min(values) if mode == "min" else max(values)
            if best_value is None or (
                stage_best < best_value if mode == "min" else stage_best > best_value
            ):
                best_value = stage_best
                best_epoch = epoch_offset + values.index(stage_best) + 1
            epoch_offset += len(values)
            if len(values) < epochs:  # early stopping: ajusta o total para o ETA ficar correto
                overall.total -= epochs - len(values)
                overall.refresh()

        overall.close()
        with warnings.catch_warnings():
            # O checkpoint guarda o estado do otimizador do estágio em que foi salvo;
            # só os pesos do modelo interessam aqui.
            warnings.filterwarnings("ignore", message="Skipping variable loading for optimizer")
            model.load_weights(str(checkpoint))
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)

        # Exporta em float32: o modelo final roda em CPU/GPU sem depender de precisão mista
        keras.mixed_precision.set_global_policy("float32")
        export_cfg = {**cfg, "model": {**cfg["model"], "weights": None}}
        export_model, _ = build_model(export_cfg, len(dataset.classes))
        export_model.set_weights(model.get_weights())
        export_model.save(run_dir / "model.keras")
        checkpoint.unlink(missing_ok=True)

        _write_history(run_dir / "history.csv", history_rows)
        train_seconds = round(time.perf_counter() - t_start, 1)
        metrics = {
            "selection": {"monitor": monitor, "best_epoch": best_epoch, "value": best_value},
            "val": {"loss": float(val_loss), "accuracy": float(val_acc)},
            "timing": {
                "train_seconds": train_seconds,
                "epochs_run": epoch_offset,
                "seconds_per_epoch": [r["seconds"] for r in history_rows],
            },
        }
        (run_dir / "model_card.json").write_text(
            json.dumps(build_model_card(cfg, dataset, metrics, env), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        say(
            "train_done",
            run_dir=run_dir,
            epoch=best_epoch,
            acc=f"{val_acc:.4f}",
            loss=f"{val_loss:.4f}",
            duration=_fmt_duration(train_seconds),
        )
        if cfg.get("evaluate_after_training", True) and len(dataset.split("test")[0]):
            from plantpipe.evaluate import evaluate

            report = evaluate(run_dir, batch_size=batch)
            tracker.log_metrics(test_metrics_for_tracking(report), step=epoch_offset)
        status = "FINISHED"
        return run_dir
    finally:
        overall.close()
        if history_rows and not (run_dir / "history.csv").exists():
            _write_history(run_dir / "history.csv", history_rows)
        tracker.finish(run_dir, status)


def _fmt_duration(seconds: float) -> str:
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes}min{sec:02d}s" if minutes else f"{sec}s"


def test_metrics_for_tracking(report: dict[str, Any]) -> dict[str, float]:
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "top2_accuracy")
    out = {f"test_{k}": float(report[k]) for k in keys}
    out["test_accuracy_ci_low"], out["test_accuracy_ci_high"] = report["ci95"]["accuracy"]
    return out


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
