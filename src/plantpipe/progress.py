"""Barras de progresso com tempo estimado (ETA), via tqdm.

Em terminais interativos mostram barra + ETA; quando a saída não é um terminal
(logs, execução em segundo plano), ficam desativadas e o código chamador imprime
linhas simples. ``PLANTPIPE_PROGRESS=0`` desativa, ``=1`` força.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any

from tqdm import tqdm

BAR_FORMAT = (
    "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]"
)


def enabled() -> bool:
    flag = os.environ.get("PLANTPIPE_PROGRESS")
    if flag is not None:
        return flag not in ("0", "false", "no")
    return sys.stderr.isatty()


def bar(total: int | None, desc: str, unit: str = "it", leave: bool = True, **kw: Any) -> tqdm:
    # Alguns terminais (CI, consoles de IDE) informam tamanho 0x0, e o tqdm então
    # esconde as barras (altura 0); nesse caso usa um tamanho fixo.
    size = shutil.get_terminal_size(fallback=(0, 0))
    if size.columns > 0 and size.lines > 0:
        sizing: dict[str, Any] = {"dynamic_ncols": True}
    else:
        sizing = {"ncols": 100, "nrows": 40}
    return tqdm(
        total=total,
        desc=desc,
        unit=unit,
        leave=leave,
        disable=not enabled(),
        bar_format=BAR_FORMAT,
        **sizing,
        **kw,
    )
