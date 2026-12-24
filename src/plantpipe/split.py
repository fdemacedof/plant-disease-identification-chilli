"""Divisão treino/validação/teste estratificada por classe e respeitando grupos.

Imagens do mesmo grupo (mesma câmera/planta/dia, ou quase-duplicatas) vão sempre
para a mesma divisão, evitando vazamento. Sem grupos, cada imagem é seu próprio
grupo e o resultado equivale a uma divisão estratificada aleatória.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence

from plantpipe.i18n import PlantpipeError, warn

SPLITS = ("train", "val", "test")


def validate_ratios(ratios: dict[str, float]) -> dict[str, float]:
    values = {s: float(ratios.get(s, 0.0)) for s in SPLITS}
    if (
        any(v < 0 for v in values.values())
        or abs(sum(values.values()) - 1.0) > 1e-6
        or values["train"] <= 0
        or values["val"] <= 0
    ):
        raise PlantpipeError("split_invalid_ratios", ratios=ratios)
    return values


def stratified_group_split(
    labels: Sequence[str],
    groups: Sequence[str],
    ratios: dict[str, float],
    seed: int,
) -> list[str]:
    """Retorna a divisão (``train``/``val``/``test``) de cada imagem, na ordem de entrada.

    Algoritmo: cada grupo é atribuído à sua classe majoritária; dentro de cada classe,
    os grupos (maiores primeiro, empates embaralhados pela semente) vão para a divisão
    com maior déficit relativo em relação à meta de imagens.
    """
    ratios = validate_ratios(ratios)
    active = [s for s in SPLITS if ratios[s] > 0]
    rng = random.Random(seed)

    members: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)

    by_label: dict[str, list[str]] = defaultdict(list)
    mixed = 0
    for g in sorted(members):
        counts = Counter(labels[i] for i in members[g])
        if len(counts) > 1:
            mixed += 1
        majority = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_label[majority].append(g)
    if mixed:
        warn("split_mixed_groups", n=mixed)

    assignment: list[str] = [""] * len(labels)
    for label in sorted(by_label):
        label_groups = by_label[label]
        rng.shuffle(label_groups)
        label_groups.sort(key=lambda g: -len(members[g]))  # sort estável: empates seguem o shuffle
        total = sum(len(members[g]) for g in label_groups)
        target = {s: ratios[s] * total for s in active}
        filled = dict.fromkeys(active, 0)

        if len(label_groups) < len(active):
            warn("split_few_groups", label=label, n=len(label_groups))

        for g in label_groups:
            split = max(active, key=lambda s: ((target[s] - filled[s]) / target[s], ratios[s]))
            filled[split] += len(members[g])
            for i in members[g]:
                assignment[i] = split

    present: dict[str, set[str]] = defaultdict(set)
    for lbl, s in zip(labels, assignment, strict=True):
        present[lbl].add(s)
    for lbl in sorted(present):
        missing = [s for s in active if s not in present[lbl]]
        if missing:
            warn("split_empty_class", label=lbl, splits=", ".join(missing))
    return assignment
