"""Fluxo completo em um comando: dados → preparação → treino → avaliação.

``plantpipe run capsicum_annuum_health`` resolve ``configs/train/<nome>.yaml``,
baixa os dados se a especificação declarar uma fonte, prepara o dataset só quando
ele não existe ou ficou desatualizado (especificação ou registro mudaram), treina,
avalia no teste e mostra um resumo. Também resolve nomes de modelo para a execução
mais recente (``runs/<nome>/<data-hora>``), usado por ``evaluate`` e ``predict``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from plantpipe.i18n import PlantpipeError, say, t

TRAIN_CONFIGS = Path("configs/train")
QUICK_DIR = "_quick"
_waiting = {"seconds": 0.0}  # tempo gasto esperando respostas (fora da duração do fluxo)


# ---------------------------------------------------------------------------
# Resolução de nomes
# ---------------------------------------------------------------------------


def resolve_train_config(name_or_path: str) -> Path:
    path = Path(name_or_path)
    if path.suffix in (".yaml", ".yml") or path.is_file():
        if not path.is_file():
            raise PlantpipeError("file_not_found", path=path)
        return path
    candidate = TRAIN_CONFIGS / f"{name_or_path}.yaml"
    if candidate.is_file():
        return candidate
    raise PlantpipeError(
        "unknown_model", name=name_or_path, available=", ".join(available_models()) or "-"
    )


def available_models() -> list[str]:
    return sorted(p.stem for p in TRAIN_CONFIGS.glob("*.yaml"))


def latest_run(name: str, runs_dir: Path = Path("runs")) -> Path | None:
    runs = sorted(p.parent for p in (runs_dir / name).glob("*/model_card.json"))
    return runs[-1] if runs else None


def resolve_run(name_or_path: str) -> Path:
    """Aceita uma pasta de execução ou o nome de um modelo (usa a execução mais recente)."""
    path = Path(name_or_path)
    if (path / "model_card.json").is_file():
        return path
    run = latest_run(name_or_path)
    if run is None:
        raise PlantpipeError("no_runs", name=name_or_path)
    return run


# ---------------------------------------------------------------------------
# Dataset atualizado
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_status(prepared: Path, spec_path: Path | None) -> str:
    """``ready``, ``missing`` ou ``stale`` (especificação ou registro mudaram)."""
    meta_path = prepared / "dataset.yaml"
    if not meta_path.is_file():
        return "missing"
    if spec_path is None:
        return "ready"
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    if meta.get("spec_sha256") != _sha256(spec_path):
        return "stale"
    registry = (prepared / meta["registry"]["path"]).resolve()
    if not registry.is_file() or _sha256(registry) != meta["registry"]["sha256"]:
        return "stale"
    return "ready"


def ensure_dataset(cfg: dict[str, Any], force: bool = False) -> None:
    from plantpipe.dataset import load_spec, prepare

    prepared = Path(cfg["dataset"])
    spec_path = Path(cfg["dataset_spec"]) if cfg.get("dataset_spec") else None
    status = dataset_status(prepared, spec_path)
    if spec_path is None:
        if status == "missing":
            raise PlantpipeError("dataset_spec_missing", dataset=prepared)
        say("run_dataset_ready", name=prepared.name)
        return

    spec = load_spec(spec_path)
    if spec.download is not None:
        from plantpipe.sources import fetch, load_source

        fetch(load_source(spec.download), Path("data"))
    if status == "ready" and not force:
        say("run_dataset_ready", name=prepared.name)
        return
    say("run_dataset_prepare", name=prepared.name, reason=status if not force else "--prepare")
    prepare(spec, prepared.parent)


# ---------------------------------------------------------------------------
# Execução completa
# ---------------------------------------------------------------------------


def quick_overrides(cfg: dict[str, Any]) -> list[str]:
    stages = [
        {**stage, "epochs": min(int(stage["epochs"]), 2 if i == 0 else 1)}
        for i, stage in enumerate(cfg["training"]["stages"])
    ]
    return [
        f"output_dir={Path(cfg['output_dir']) / QUICK_DIR}",
        "training.stages=" + json.dumps(stages),
    ]


def confirm(key: str, assume_yes: bool = False, **kwargs: object) -> bool:
    """Pergunta S/n no terminal. Sem terminal interativo (logs, CI) ou com ``--yes``,
    segue sem perguntar. Enter = sim."""
    if assume_yes or not sys.stdin.isatty():
        return True
    prompt = t(key, **kwargs) + t("confirm_suffix")
    while True:
        t0 = time.perf_counter()
        try:
            answer = input(prompt).strip().casefold()
        except EOFError:
            return False
        finally:
            _waiting["seconds"] += time.perf_counter() - t0
        if answer in ("", "s", "sim", "y", "yes"):
            return True
        if answer in ("n", "nao", "não", "no"):
            return False


def print_dataset_summary(path: str | Path) -> None:
    """Tabela de imagens por classe e divisão de um dataset preparado."""
    from plantpipe.dataset import load_prepared
    from plantpipe.split import SPLITS

    meta, _, source = load_prepared(path)
    print(f"{meta['name']}  ({meta['species']['scientific_name']} / {meta['task']})")
    print(f"  {t('label_source')}: {source}")
    width = max(len(c) for c in meta["classes"])
    header = "  ".join(f"{s:>6}" for s in SPLITS)
    print(f"  {'':{width}}  {header}  {'total':>6}")
    for cid in meta["classes"]:
        c = meta["counts"][cid]
        cells = "  ".join(f"{c[s]:>6}" for s in SPLITS)
        print(f"  {cid:{width}}  {cells}  {sum(c.values()):>6}")
    tot = meta["totals"]
    cells = "  ".join(f"{tot[s]:>6}" for s in SPLITS)
    print(f"  {'':{width}}  {cells}  {sum(tot.values()):>6}")
    g = meta["groups"]
    print(
        f"  {t('label_groups')}: {g['n_groups']}  |  {t('label_bursts')}: {g.get('burst_links', 0)}"
        f"  |  {t('label_near_dups')}: {g['near_duplicate_links']}"
        f"  |  {t('label_excluded')}: {meta['excluded']}"
    )


def run(
    name_or_path: str,
    overrides: list[str] | None = None,
    track: str | None = None,
    quick: bool = False,
    force_prepare: bool = False,
    assume_yes: bool = False,
) -> dict[str, Any] | None:
    """Executa dados → treino → avaliação, confirmando com o usuário entre as etapas.

    Retorna o resumo, ou ``None`` se o usuário interromper antes do treino.
    """
    from plantpipe.config import load_config

    t0 = time.perf_counter()
    _waiting["seconds"] = 0.0
    config_path = resolve_train_config(name_or_path)
    extra = list(overrides or [])
    if track == "mlflow":
        extra.append("tracking.mlflow=true")
    cfg = load_config(config_path, extra)
    if quick:
        cfg = load_config(config_path, extra + quick_overrides(cfg))
    name = cfg["name"]

    # 1) Dados
    say("run_step", step=1, total=3, what=t("run_label_data"), name=name)
    ensure_dataset(cfg, force=force_prepare)
    print_dataset_summary(cfg["dataset"])
    if not confirm("confirm_train", assume_yes, name=name):
        say("run_stopped", cmd=f"plantpipe run {name_or_path}")
        return None

    # 2) Treino (a avaliação vem como etapa separada, para poder confirmar antes)
    say("run_step", step=2, total=3, what=t("run_label_train"), name=name)
    from plantpipe.train import train

    run_dir = train({**cfg, "evaluate_after_training": False})
    summary: dict[str, Any] = {
        "name": name,
        "run_dir": str(run_dir),
        "seconds": None,
        "test": None,
        "quick": quick,
    }

    # 3) Avaliação no teste
    from plantpipe.data import PreparedDataset

    has_test = bool(len(PreparedDataset(cfg["dataset"]).split("test")[0]))
    if has_test and confirm("confirm_eval", assume_yes):
        say("run_step", step=3, total=3, what=t("run_label_eval"), name=name)
        from plantpipe.evaluate import evaluate
        from plantpipe.tracking import log_to_existing_run
        from plantpipe.train import test_metrics_for_tracking

        report = evaluate(run_dir, batch_size=int(cfg["training"]["batch_size"]))
        out = run_dir / "eval" / f"{report['dataset']}-{report['split']}"
        log_to_existing_run(run_dir, test_metrics_for_tracking(report), out)
        summary["test"] = report
    elif has_test:
        target = run_dir if quick else name
        say("run_stopped", cmd=f"plantpipe evaluate {target}")

    summary["seconds"] = round(time.perf_counter() - t0 - _waiting["seconds"], 1)
    _print_summary(summary)
    return summary


def _print_summary(s: dict[str, Any]) -> None:
    from plantpipe.train import _fmt_duration

    say("run_done", name=s["name"], duration=_fmt_duration(s["seconds"]))
    test = s["test"]
    if test:
        lo, hi = test["ci95"]["accuracy"]
        say(
            "run_test",
            acc=f"{test['accuracy']:.1%}",
            lo=f"{lo:.1%}",
            hi=f"{hi:.1%}",
            f1=f"{test['macro_f1']:.3f}",
        )
    say("run_model", path=s["run_dir"])
    if s["quick"]:
        say("run_quick_note")
    else:
        say("run_next", name=s["name"])


# ---------------------------------------------------------------------------
# Listagem
# ---------------------------------------------------------------------------


def list_models() -> list[dict[str, Any]]:
    from plantpipe.config import load_config

    rows = []
    for name in available_models():
        cfg = load_config(TRAIN_CONFIGS / f"{name}.yaml")
        spec = Path(cfg["dataset_spec"]) if cfg.get("dataset_spec") else None
        run_dir = latest_run(cfg["name"], Path(cfg["output_dir"]))
        test = None
        if run_dir is not None:
            card = json.loads((run_dir / "model_card.json").read_text(encoding="utf-8"))
            test = (card["metrics"].get("test") or {}).get("accuracy")
        rows.append(
            {
                "name": name,
                "dataset": dataset_status(Path(cfg["dataset"]), spec),
                "run": run_dir.name if run_dir else None,
                "test_accuracy": test,
            }
        )
    return rows
