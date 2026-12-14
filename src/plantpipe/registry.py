"""Registro de rótulos: classes padronizadas por espécie e tarefa.

Cada arquivo ``labels/<especie>.yaml`` descreve uma espécie e suas tarefas
(ex.: ``health``, ``phenology``). Cada classe tem um ``id`` curto em
``snake_case`` ASCII, nomes bilíngues, aliases (nomes originais nos datasets)
e metadados científicos opcionais (escala fenológica, agente causal, AGROVOC).
"""

from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from plantpipe.i18n import PlantpipeError

ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
CATEGORIES = ("healthy", "biotic", "abiotic", "stage", "condition")
LANGS = ("pt_BR", "en")


def normalize_name(name: str) -> str:
    """Normaliza nomes de pasta/alias: sem acentos, minúsculas, separadores unificados.

    ``"White spot"``, ``"White_Spot"`` e ``"white-spot"`` viram ``"white spot"``.
    """
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[\s_\-.]+", " ", text.casefold())
    return text.strip()


@dataclass(frozen=True)
class LabelClass:
    id: str
    name: dict[str, str]
    aliases: tuple[str, ...] = ()
    category: str | None = None
    stage: dict[str, str] | None = None
    agent: str | None = None
    agrovoc: str | None = None
    notes: str | None = None

    def to_card(self) -> dict[str, Any]:
        """Metadados exportados para o model card (sem aliases)."""
        data = {
            "id": self.id,
            "name": dict(self.name),
            "category": self.category,
            "stage": dict(self.stage) if self.stage else None,
            "agent": self.agent,
            "agrovoc": self.agrovoc,
        }
        return {k: v for k, v in data.items() if v is not None}


@dataclass(frozen=True)
class Task:
    name: str
    description: dict[str, str]
    classes: tuple[LabelClass, ...]
    _lookup: dict[str, str] = field(default_factory=dict, repr=False, compare=False)

    @property
    def class_ids(self) -> list[str]:
        return [c.id for c in self.classes]

    def get(self, class_id: str) -> LabelClass:
        return next(c for c in self.classes if c.id == class_id)

    def match(self, folder_name: str) -> str | None:
        """Retorna o id da classe cujo id, nome ou alias corresponde ao nome da pasta."""
        return self._lookup.get(normalize_name(folder_name))

    def suggest(self, folder_name: str) -> str | None:
        """Sugere o id mais parecido (para mensagens de erro); nunca aplicado automaticamente."""
        hits = difflib.get_close_matches(normalize_name(folder_name), self._lookup, n=1, cutoff=0.7)
        return self._lookup[hits[0]] if hits else None


@dataclass(frozen=True)
class Registry:
    path: Path
    sha256: str
    species: dict[str, Any]
    tasks: dict[str, Task]

    def task(self, name: str) -> Task:
        if name not in self.tasks:
            raise PlantpipeError(
                "registry_unknown_task",
                task=name,
                path=self.path,
                available=", ".join(self.tasks),
            )
        return self.tasks[name]


def _fail(path: Path, detail: str) -> PlantpipeError:
    return PlantpipeError("registry_invalid", path=path, detail=detail)


def _bilingual(value: Any, where: str, path: Path) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(value.get(lang), str) and value[lang] for lang in LANGS
    ):
        raise _fail(path, f"{where}: requer pt_BR e en / requires pt_BR and en")
    return {lang: value[lang] for lang in LANGS}


def _parse_class(raw: Any, where: str, path: Path) -> LabelClass:
    if not isinstance(raw, dict):
        raise _fail(path, f"{where}: classe deve ser um mapeamento / class must be a mapping")
    cid = raw.get("id")
    if not isinstance(cid, str) or not ID_PATTERN.match(cid):
        raise _fail(path, f"{where}: id inválido / invalid id {cid!r} (snake_case ASCII)")
    where = f"{where}.{cid}"
    category = raw.get("category")
    if category is not None and category not in CATEGORIES:
        raise _fail(path, f"{where}: category deve ser um de / must be one of {CATEGORIES}")
    stage = raw.get("stage")
    if stage is not None and not (
        isinstance(stage, dict) and isinstance(stage.get("scale"), str) and "code" in stage
    ):
        raise _fail(path, f"{where}: stage requer / requires {{scale, code}}")
    aliases = raw.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise _fail(path, f"{where}: aliases deve ser lista de textos / must be a list of strings")
    return LabelClass(
        id=cid,
        name=_bilingual(raw.get("name"), f"{where}.name", path),
        aliases=tuple(aliases),
        category=category,
        stage={k: str(v) for k, v in stage.items()} if stage else None,
        agent=raw.get("agent"),
        agrovoc=raw.get("agrovoc"),
        notes=raw.get("notes"),
    )


def _build_lookup(task_name: str, classes: list[LabelClass], path: Path) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for cls in classes:
        for name in (cls.id, *cls.name.values(), *cls.aliases):
            key = normalize_name(name)
            owner = lookup.setdefault(key, cls.id)
            if owner != cls.id:
                raise _fail(
                    path,
                    f"tasks.{task_name}: '{name}' é ambíguo entre / is ambiguous between "
                    f"'{owner}' e/and '{cls.id}'",
                )
    return lookup


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    if not path.is_file():
        raise PlantpipeError("file_not_found", path=path)
    content = path.read_bytes()
    try:
        raw = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise PlantpipeError("invalid_yaml", path=path, detail=exc) from exc
    if not isinstance(raw, dict):
        raise _fail(path, "raiz deve ser um mapeamento / root must be a mapping")
    if raw.get("schema_version") != 1:
        raise _fail(path, "schema_version deve ser 1 / must be 1")

    species = raw.get("species")
    if not isinstance(species, dict) or not isinstance(species.get("scientific_name"), str):
        raise _fail(path, "species.scientific_name é obrigatório / is required")

    raw_tasks = raw.get("tasks")
    if not isinstance(raw_tasks, dict) or not raw_tasks:
        raise _fail(path, "tasks é obrigatório / is required")

    tasks: dict[str, Task] = {}
    for task_name, task_raw in raw_tasks.items():
        if not ID_PATTERN.match(str(task_name)) or not isinstance(task_raw, dict):
            raise _fail(path, f"tasks.{task_name}: nome ou conteúdo inválido / invalid")
        raw_classes = task_raw.get("classes")
        if not isinstance(raw_classes, list) or len(raw_classes) < 2:
            raise _fail(path, f"tasks.{task_name}: requer 2+ classes / requires 2+ classes")
        classes = [_parse_class(c, f"tasks.{task_name}", path) for c in raw_classes]
        ids = [c.id for c in classes]
        if len(set(ids)) != len(ids):
            raise _fail(path, f"tasks.{task_name}: ids duplicados / duplicate ids")
        tasks[task_name] = Task(
            name=task_name,
            description=_bilingual(
                task_raw.get("description"), f"tasks.{task_name}.description", path
            ),
            classes=tuple(classes),
            _lookup=_build_lookup(task_name, classes, path),
        )

    return Registry(
        path=path,
        sha256=hashlib.sha256(content).hexdigest(),
        species=species,
        tasks=tasks,
    )
