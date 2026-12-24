"""Ponto de entrada da linha de comando ``plantpipe``."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from plantpipe import __version__
from plantpipe.i18n import PlantpipeError, get_language, set_language, t


def _help(pt: str, en: str) -> str:
    return en if get_language() == "en" else pt


def _cmd_download(args: argparse.Namespace) -> int:
    from plantpipe.sources import fetch, load_source

    fetch(load_source(args.source), Path(args.data_dir), keep_archives=not args.delete_archives)
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    from plantpipe.dataset import load_spec, prepare

    prepare(load_spec(args.spec), Path(args.out), workers=args.workers)
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from plantpipe.workflow import print_dataset_summary

    print_dataset_summary(args.dataset)
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from plantpipe.config import load_config
    from plantpipe.train import train

    overrides = list(args.set or [])
    if args.track == "mlflow":
        overrides.append("tracking.mlflow=true")
    train(load_config(args.config, overrides))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from plantpipe.evaluate import evaluate
    from plantpipe.tracking import log_to_existing_run
    from plantpipe.train import test_metrics_for_tracking
    from plantpipe.workflow import resolve_run

    run_dir = resolve_run(args.run)
    report = evaluate(run_dir, args.dataset, args.split, args.batch_size)
    if args.dataset is None and args.split == "test":
        out = run_dir / "eval" / f"{report['dataset']}-{report['split']}"
        log_to_existing_run(run_dir, test_metrics_for_tracking(report), out)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    import json as _json

    from plantpipe.predict import Predictor
    from plantpipe.workflow import resolve_run

    clf = Predictor(resolve_run(args.run))
    lang = "en" if get_language() == "en" else "pt_BR"
    results = clf.predict(args.images, top_k=args.top_k)
    if args.json:
        print(_json.dumps(results, indent=2, ensure_ascii=False))
        return 0
    for r in results:
        print(f"{r['path']}: {r['name'][lang]} [{r['class_id']}] {r['confidence']:.1%}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from plantpipe.workflow import run

    for name in args.models:
        result = run(
            name,
            args.set,
            args.track,
            quick=args.quick,
            force_prepare=args.prepare,
            assume_yes=args.yes,
        )
        if result is None:  # usuário interrompeu: não segue para os próximos modelos
            break
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    from plantpipe.workflow import list_models

    rows = list_models()
    headers = t("list_columns").split("|")
    table = [
        [
            r["name"],
            t(f"list_status_{r['dataset']}"),
            r["run"] or "-",
            f"{r['test_accuracy']:.1%}" if r["test_accuracy"] is not None else "-",
        ]
        for r in rows
    ]
    widths = [max(len(x) for x in col) for col in zip(headers, *table, strict=False)]
    print(t("list_header"))
    for line in [headers, *table]:
        print("  " + "  ".join(f"{x:<{w}}" for x, w in zip(line, widths, strict=True)))
    print()
    print(t("list_hint"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    h = _help
    parser = argparse.ArgumentParser(
        prog="plantpipe",
        description=h(
            "Pipeline de treinamento para saúde e fenologia de plantas.",
            "Training pipeline for plant health and phenology.",
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--lang", choices=["pt", "en"], help=h("idioma das mensagens", "message language")
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser(
        "run",
        help=h(
            "fluxo completo: dados → preparação → treino → avaliação",
            "full workflow: data → preparation → training → evaluation",
        ),
    )
    p.add_argument(
        "models",
        nargs="+",
        metavar="MODEL",
        help=h(
            "nome(s) em configs/train (ex.: capsicum_annuum_health) ou caminho do YAML",
            "name(s) in configs/train (e.g. capsicum_annuum_health) or YAML path",
        ),
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help=h(
            "teste rápido: 1–2 épocas por estágio, salvo em runs/_quick",
            "quick test: 1–2 epochs per stage, saved under runs/_quick",
        ),
    )
    p.add_argument(
        "--prepare",
        action="store_true",
        help=h(
            "prepara o dataset de novo mesmo se atualizado",
            "re-prepare the dataset even if up to date",
        ),
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help=h("sobrescreve a configuração", "override the config"),
    )
    p.add_argument(
        "--track", choices=["mlflow"], help=h("registra também no MLflow", "also log to MLflow")
    )
    p.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help=h(
            "não pergunta entre as etapas (para scripts)",
            "do not ask between steps (for scripts)",
        ),
    )
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser(
        "list",
        help=h(
            "lista modelos, datasets e últimos treinos", "list models, datasets and latest runs"
        ),
    )
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser(
        "download", help=h("baixa e extrai um dataset", "download and extract a dataset")
    )
    p.add_argument(
        "source",
        help=h("arquivo de fonte (configs/sources/*.yaml)", "source file (configs/sources/*.yaml)"),
    )
    p.add_argument(
        "--data-dir",
        default="data",
        help=h("pasta de dados (padrão: data)", "data folder (default: data)"),
    )
    p.add_argument(
        "--delete-archives",
        action="store_true",
        help=h("apaga os .zip após extrair", "delete the .zip files after extracting"),
    )
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser(
        "prepare-dataset",
        help=h(
            "padroniza classes, valida imagens e divide o dataset",
            "standardize classes, validate images and split the dataset",
        ),
    )
    p.add_argument(
        "spec",
        help=h("especificação (configs/datasets/*.yaml)", "spec file (configs/datasets/*.yaml)"),
    )
    p.add_argument(
        "--out",
        default="data/prepared",
        help=h("pasta de saída (padrão: data/prepared)", "output folder (default: data/prepared)"),
    )
    p.add_argument(
        "--workers", type=int, default=None, help=h("processos paralelos", "parallel processes")
    )
    p.set_defaults(func=_cmd_prepare)

    p = sub.add_parser(
        "inspect", help=h("resume um dataset preparado", "summarize a prepared dataset")
    )
    p.add_argument("dataset", help=h("pasta do dataset preparado", "prepared dataset folder"))
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("train", help=h("treina um modelo", "train a model"))
    p.add_argument(
        "config",
        help=h("configuração (configs/train/*.yaml)", "config file (configs/train/*.yaml)"),
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help=h(
            "sobrescreve um valor da configuração (repetível), ex.: training.batch_size=16",
            "override a config value (repeatable), e.g. training.batch_size=16",
        ),
    )
    p.add_argument(
        "--track", choices=["mlflow"], help=h("registra também no MLflow", "also log to MLflow")
    )
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("evaluate", help=h("avalia um modelo treinado", "evaluate a trained model"))
    p.add_argument(
        "run",
        help=h(
            "nome do modelo (usa o treino mais recente) ou pasta da execução",
            "model name (uses the latest run) or run folder",
        ),
    )
    p.add_argument(
        "--dataset",
        help=h(
            "dataset preparado a avaliar (padrão: o do treino)",
            "prepared dataset to evaluate (default: the training one)",
        ),
    )
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("predict", help=h("classifica imagens", "classify images"))
    p.add_argument(
        "run",
        help=h(
            "nome do modelo (usa o treino mais recente) ou pasta da execução",
            "model name (uses the latest run) or run folder",
        ),
    )
    p.add_argument("images", nargs="+", help=h("arquivos de imagem", "image files"))
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--json", action="store_true", help=h("saída em JSON", "JSON output"))
    p.set_defaults(func=_cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Silencia os logs internos do TensorFlow/absl antes de qualquer import dele
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    argv = list(sys.argv[1:] if argv is None else argv)
    # --lang precisa valer antes de montar os textos de ajuda
    for i, arg in enumerate(argv):
        if arg == "--lang" and i + 1 < len(argv):
            set_language(argv[i + 1])
        elif arg.startswith("--lang="):
            set_language(arg.split("=", 1)[1])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except PlantpipeError as exc:
        print(t("error", msg=exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
