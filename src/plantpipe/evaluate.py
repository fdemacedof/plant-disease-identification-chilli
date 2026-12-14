"""Avaliação de um modelo treinado sobre uma divisão de um dataset preparado.

Por padrão avalia a divisão ``test`` do dataset usado no treino. Pode avaliar
qualquer dataset preparado cujas classes existam no modelo (ex.: fotos próprias).

Saída em ``<run>/eval/<dataset>-<divisão>/``:
- ``metrics.json``: acurácia, acurácia balanceada, F1 macro/ponderado, top-2 e
  intervalos de confiança de 95% por bootstrap de grupos
- ``per_class.csv``: precisão, revocação, F1 e suporte por classe
- ``confusion_matrix.csv`` e ``confusion_matrix.png``
- ``predictions.csv``: predição e probabilidades de cada imagem
- ``errors.png``: miniaturas dos erros mais confiantes, para revisão
Quando é a divisão de teste do próprio dataset de treino, as métricas também são
gravadas no ``model_card.json``.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from plantpipe import progress
from plantpipe.i18n import PlantpipeError, get_language, say, t

# Rampa sequencial azul (claro → escuro) e tinta de texto; ver skill de dataviz
BLUE_RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK = "#1f1f1e"
INK_MUTED = "#6b6a66"
N_BOOTSTRAP = 1000


def _metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, k: int) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    labels = list(range(k))
    top2 = np.argsort(-probs, axis=1)[:, :2]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "top2_accuracy": float(np.mean([yi in row for yi, row in zip(y, top2, strict=True)])),
    }


def group_bootstrap_ci(
    y: np.ndarray,
    pred: np.ndarray,
    groups: list[str],
    k: int,
    n: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, list[float]]:
    """IC de 95% reamostrando *grupos* (não imagens): imagens do mesmo grupo são
    correlacionadas, e reamostrá-las isoladamente subestimaria a incerteza."""
    from sklearn.metrics import accuracy_score, f1_score

    uniq = sorted(set(groups))
    index = {g: i for i, g in enumerate(uniq)}
    members: list[list[int]] = [[] for _ in uniq]
    for i, g in enumerate(groups):
        members[index[g]].append(i)
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[j] for j in pick])
        accs.append(accuracy_score(y[idx], pred[idx]))
        f1s.append(
            f1_score(y[idx], pred[idx], labels=list(range(k)), average="macro", zero_division=0)
        )
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"accuracy": pct(accs), "macro_f1": pct(f1s), "n_groups": len(uniq), "resamples": n}


def plot_confusion(cm: np.ndarray, names: list[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    row_sum = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
    k = len(names)
    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    size = max(4.5, 0.85 * k + 2.2)
    fig, ax = plt.subplots(figsize=(size + 1.2, size), dpi=150)
    im = ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    # Linhas brancas de 2 px separam as células
    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(k):
        for j in range(k):
            if cm[i, j] == 0:
                continue
            color = "white" if norm[i, j] > 0.55 else INK
            ax.text(
                j, i - 0.12, f"{norm[i, j]:.0%}", ha="center", va="center", color=color, fontsize=9
            )
            ax.text(j, i + 0.22, f"n={cm[i, j]}", ha="center", va="center", color=color, fontsize=7)
    pt = get_language() != "en"
    ax.set_xticks(range(k), names, rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(k), names, fontsize=8, color=INK)
    ax.set_xlabel("Predição" if pt else "Predicted", color=INK_MUTED)
    ax.set_ylabel("Real" if pt else "Actual", color=INK_MUTED)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(
        "Proporção da linha (revocação)" if pt else "Row share (recall)", color=INK_MUTED
    )
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_errors(
    rows: list[dict[str, Any]], source_paths: list[str], path: Path, limit: int = 24
) -> None:
    """Grade com os erros mais confiantes: rótulo real → predito (confiança)."""
    from PIL import Image, ImageDraw

    errors = sorted((r for r in rows if not r["correct"]), key=lambda r: -r["confidence"])[:limit]
    if not errors:
        return
    thumb, label_h, cols = 180, 34, 6
    n_rows = (len(errors) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, n_rows * (thumb + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(errors):
        img = Image.open(source_paths[r["_i"]]).convert("RGB")
        img.thumbnail((thumb - 6, thumb - 6))
        x, y = (k % cols) * thumb, (k // cols) * (thumb + label_h)
        sheet.paste(img, (x + 3, y + label_h))
        draw.text((x + 3, y + 2), f"{r['true']} ->", fill=INK)
        draw.text((x + 3, y + 16), f"{r['pred']} ({r['confidence']:.0%})", fill="#a11d1d")
    sheet.save(path)


def evaluate(
    run_dir: str | Path,
    dataset_path: str | Path | None = None,
    split: str = "test",
    batch_size: int = 32,
) -> dict[str, Any]:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    from plantpipe.data import PreparedDataset

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    run_dir = Path(run_dir)
    card_path = run_dir / "model_card.json"
    if not card_path.is_file():
        raise PlantpipeError("file_not_found", path=card_path)
    card = json.loads(card_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    dataset = PreparedDataset(dataset_path or cfg["dataset"])
    own_test = dataset.meta["name"] == card["training"]["dataset"] and split == "test"

    model_classes = [c["id"] for c in card["classes"]]
    unknown = sorted(set(dataset.classes) - set(model_classes))
    if unknown:
        raise PlantpipeError("eval_unknown_classes", classes=", ".join(unknown), model=card["name"])

    paths, y_ds, rows = dataset.split(split)
    if not paths:
        raise PlantpipeError("eval_empty_split", split=split, dataset=dataset.meta["name"])
    # Índices do dataset → índices do modelo (as ordens podem diferir)
    y = np.array([model_classes.index(dataset.classes[i]) for i in y_ds])
    size = int(card["input"]["shape"][0])
    say("eval_start", model=card["name"], dataset=dataset.meta["name"], split=split, n=len(paths))

    model = keras.models.load_model(run_dir / "model.keras")
    crop = bool(card["input"].get("crop_to_alpha", False))
    ds = dataset.tf_dataset(
        split, size, batch_size, shuffle=False, seed=0, cache=False, crop_alpha=crop
    )
    n_batches = -(-len(paths) // batch_size)
    with progress.bar(n_batches, t("progress_predict"), unit="lote") as pbar:

        class _Bar(keras.callbacks.Callback):
            def on_predict_batch_end(self, batch: int, logs: dict | None = None) -> None:
                pbar.update(1)

        probs = model.predict(ds, verbose=0, callbacks=[_Bar()])
    pred = probs.argmax(axis=1)
    k = len(model_classes)

    summary = _metrics(y, pred, probs, k)
    summary["ci95"] = group_bootstrap_ci(y, pred, [r["group"] for r in rows], k)
    summary["n_images"] = len(paths)

    out = run_dir / "eval" / f"{dataset.meta['name']}-{split}"
    out.mkdir(parents=True, exist_ok=True)

    prec, rec, f1, support = precision_recall_fscore_support(
        y, pred, labels=list(range(k)), average=None, zero_division=0
    )
    per_class = [
        {
            "class": cid,
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(support[i]),
        }
        for i, cid in enumerate(model_classes)
    ]
    with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)

    cm = confusion_matrix(y, pred, labels=list(range(k)))
    with (out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["actual \\ predicted", *model_classes])
        for cid, line in zip(model_classes, cm, strict=True):
            writer.writerow([cid, *line.tolist()])
    title = (
        f"{card['name']} · {split} · n={len(paths)} · "
        f"{'acurácia' if get_language() != 'en' else 'accuracy'} {summary['accuracy']:.1%}"
    )
    plot_confusion(cm, model_classes, title, out / "confusion_matrix.png")

    pred_rows = []
    for i, (row, p) in enumerate(zip(rows, probs, strict=True)):
        pred_rows.append(
            {
                "_i": i,
                "path": row["path"],
                "group": row["group"],
                "true": model_classes[y[i]],
                "pred": model_classes[pred[i]],
                "confidence": float(p[pred[i]]),
                "correct": bool(y[i] == pred[i]),
                **{f"p_{cid}": round(float(v), 5) for cid, v in zip(model_classes, p, strict=True)},
            }
        )
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = [f for f in pred_rows[0] if f != "_i"]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(pred_rows)
    plot_errors(pred_rows, paths, out / "errors.png")

    report = {
        "model": card["name"],
        "dataset": dataset.meta["name"],
        "split": split,
        "manifest_sha256": dataset.meta["manifest_sha256"],
        **summary,
        "per_class": per_class,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if own_test:
        card["metrics"]["test"] = {**summary, "per_class": per_class}
        card_path.write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")

    lo, hi = summary["ci95"]["accuracy"]
    say(
        "eval_done",
        acc=f"{summary['accuracy']:.1%}",
        lo=f"{lo:.1%}",
        hi=f"{hi:.1%}",
        f1=f"{summary['macro_f1']:.3f}",
        path=out,
    )
    return report
