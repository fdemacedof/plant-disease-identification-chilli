"""Ponto de entrada da linha de comando. Os subcomandos são adicionados nas próximas fases."""

from __future__ import annotations

import argparse

from plantpipe import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plantpipe",
        description="Pipeline de treinamento para saúde e fenologia de plantas.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
