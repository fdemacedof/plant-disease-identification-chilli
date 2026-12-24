"""Preparação de datasets: varredura, padronização de classes, validação e divisão.

Entrada: uma especificação YAML (``configs/datasets/<nome>.yaml``) que aponta para
uma pasta no formato "uma subpasta por classe" (aninhamento é permitido: a classe
é sempre a pasta que contém a imagem) e para um registro de rótulos.

Saída em ``<out>/<nome>/``:
- ``manifest.csv``: uma linha por imagem válida (caminho, classe, hash, grupo, divisão)
- ``excluded.csv``: imagens descartadas e o motivo
- ``dataset.yaml``: classes na ordem dos índices do modelo, contagens e proveniência
As imagens não são copiadas; o manifesto referencia a pasta de origem.
"""

from __future__ import annotations

import csv
import hashlib
import io
import multiprocessing
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import ExifTags, Image, UnidentifiedImageError

from plantpipe import __version__, progress
from plantpipe.i18n import PlantpipeError, say, t, warn
from plantpipe.registry import Task, load_registry, normalize_name
from plantpipe.split import SPLITS, stratified_group_split, validate_ratios

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
# Formatos que tf.io.decode_image consegue ler
DECODABLE_FORMATS = {"JPEG", "PNG", "BMP", "GIF"}
HASH_SIZE = 16  # dHash 16x16 = 256 bits
MANIFEST_FIELDS = [
    "path", "label", "source_folder", "sha256", "dhash", "width", "height",
    "captured_at", "clock", "group", "split",
]  # fmt: skip
# Carimbos de tempo em nomes de arquivo. AAAAMMDD_HHMMSS (padrão de apps de câmera) é
# confiável; epoch em ms (13 dígitos) costuma ser o horário de exportação/salvamento,
# não o de captura, e por isso só é usado se habilitado explicitamente.
_EPOCH_MS = re.compile(r"(?<!\d)(1[0-9]{12})(?!\d)")
_YMD_HMS = re.compile(r"(?<!\d)(20\d{6})[_-]?(\d{6})(?!\d)")


# ---------------------------------------------------------------------------
# Especificação
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    path: Path
    name: str
    source: Path
    labels: Path
    task: str
    ignore_folders: list[str] = field(default_factory=list)
    min_images_per_class: int = 0
    group_regex: str | None = None
    group_csv: dict[str, str] | None = None
    near_duplicates: bool = True
    near_duplicate_max_distance: int = 10
    time_grouping: bool = True
    time_sources: tuple[str, ...] = ("exif", "filename")
    time_max_gap_seconds: float = 3.0
    split: dict[str, float] = field(
        default_factory=lambda: {"train": 0.7, "val": 0.15, "test": 0.15}
    )
    seed: int = 42
    download: Path | None = None  # configs/sources/<fonte>.yaml (opcional)
    raw: dict[str, Any] = field(default_factory=dict)


def load_spec(path: str | Path, base_dir: Path | None = None) -> DatasetSpec:
    """Carrega a especificação; caminhos relativos são resolvidos a partir de ``base_dir``
    (padrão: diretório atual, i.e. a raiz do projeto)."""
    path = Path(path)
    base = base_dir or Path.cwd()
    if not path.is_file():
        raise PlantpipeError("file_not_found", path=path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise PlantpipeError("invalid_yaml", path=path, detail=exc) from exc
    for key in ("name", "source", "labels", "task"):
        if not raw.get(key):
            raise PlantpipeError("invalid_yaml", path=path, detail=f"'{key}' obrigatório/required")

    groups = raw.get("groups") or {}
    near = groups.get("near_duplicates", {})
    timecfg = groups.get("time", {})
    split = dict(raw.get("split") or {})
    seed = int(split.pop("seed", 42))
    spec = DatasetSpec(
        path=path,
        name=str(raw["name"]),
        source=(base / raw["source"]).resolve(),
        labels=(base / raw["labels"]).resolve(),
        task=str(raw["task"]),
        ignore_folders=list(raw.get("ignore_folders") or []),
        min_images_per_class=int(raw.get("min_images_per_class") or 0),
        group_regex=groups.get("regex"),
        group_csv=groups.get("csv"),
        near_duplicates=bool(near.get("enabled", True)),
        near_duplicate_max_distance=int(near.get("max_distance", 10)),
        time_grouping=bool(timecfg.get("enabled", True)),
        time_sources=tuple(timecfg.get("sources", ("exif", "filename"))),
        time_max_gap_seconds=float(timecfg.get("max_gap_seconds", 3.0)),
        seed=seed,
        download=(base / raw["download"]).resolve() if raw.get("download") else None,
        raw=raw,
    )
    if split:
        spec.split = validate_ratios(split)
    if spec.group_csv:
        spec.group_csv = {**spec.group_csv, "path": str((base / spec.group_csv["path"]).resolve())}
    return spec


# ---------------------------------------------------------------------------
# Varredura e validação
# ---------------------------------------------------------------------------


@dataclass
class ImageInfo:
    path: str  # relativo à origem, com "/"
    label: str
    source_folder: str
    sha256: str = ""
    dhash: str = ""
    width: int = 0
    height: int = 0
    captured_at: str = ""  # ISO 8601, sem fuso (relógio da câmera)
    clock: str = ""  # origem do horário: "exif:<modelo>" ou "filename"
    error: str | None = None
    group: str = ""
    split: str = ""


def scan(
    source: Path, task: Task, ignore_folders: list[str], registry_name: str = "?"
) -> tuple[list[ImageInfo], int]:
    """Lista as imagens e mapeia cada pasta de classe para um id do registro."""
    if not source.is_dir():
        raise PlantpipeError("dir_not_found", path=source)
    say("prepare_scanning", path=source)
    ignored_norm = {normalize_name(f) for f in ignore_folders}
    images: list[ImageInfo] = []
    unmatched: dict[str, int] = {}
    folders: set[str] = set()
    n_other = 0
    for root, dirs, files in os.walk(source):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        folder = Path(root).name
        for fname in sorted(files):
            if fname.startswith("."):
                continue
            if Path(fname).suffix.lower() not in IMAGE_EXTENSIONS:
                n_other += 1
                continue
            if normalize_name(folder) in ignored_norm:
                continue
            rel = Path(root, fname).relative_to(source).as_posix()
            label = task.match(folder)
            if label is None:
                unmatched[folder] = unmatched.get(folder, 0) + 1
                continue
            folders.add(folder)
            images.append(ImageInfo(path=rel, label=label, source_folder=folder))

    if unmatched:
        lines = []
        for folder, n in sorted(unmatched.items()):
            hint = task.suggest(folder)
            extra = f" ({t('prepare_suggestion', id=hint)})" if hint else ""
            lines.append(f"  - {folder} [{n}]{extra}")
        raise PlantpipeError(
            "prepare_unmatched", registry=registry_name, task=task.name, details="\n".join(lines)
        )
    say("prepare_found", n_images=len(images), n_folders=len(folders), n_ignored=n_other)
    return images, n_other


def _dhash(img: Image.Image, size: int = HASH_SIZE) -> str:
    """Hash perceptual por diferença (dHash): robusto a reescala e compressão."""
    gray = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS))
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def _exif_time(img: Image.Image) -> tuple[str, str]:
    """(horário ISO com subsegundos, "exif:<modelo>") a partir do EXIF, ou ("", "")."""
    try:
        exif = img.getexif()
        ifd = exif.get_ifd(ExifTags.IFD.Exif)
        raw = ifd.get(ExifTags.Base.DateTimeOriginal) or exif.get(ExifTags.Base.DateTime)
        if not raw:
            return "", ""
        when = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
        sub = str(ifd.get(ExifTags.Base.SubsecTimeOriginal) or "").strip()
        if sub.isdigit():
            when = when.replace(microsecond=int(sub.ljust(6, "0")[:6]))
        model = str(exif.get(ExifTags.Base.Model) or "?").strip()
        return when.isoformat(), f"exif:{model}"
    except (ValueError, TypeError, KeyError, OSError):
        return "", ""


def filename_time(name: str) -> tuple[str, str]:
    """(horário ISO, tipo) extraído do nome do arquivo, ou ("", "").

    Tipos: ``filename`` (AAAAMMDD_HHMMSS) e ``filename_epoch_ms`` (13 dígitos).
    """
    stem = Path(name).stem
    if m := _YMD_HMS.search(stem):
        try:
            when = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return when.isoformat(), "filename"
        except ValueError:
            pass
    if m := _EPOCH_MS.search(stem):
        when = datetime.fromtimestamp(int(m.group(1)) / 1000, tz=timezone.utc)
        return when.replace(tzinfo=None).isoformat(), "filename_epoch_ms"
    return "", ""


def _inspect_one(path: Path) -> tuple[str, str, int, int, str, str, str | None]:
    """Retorna (sha256, dhash, largura, altura, horário, relógio, erro). Roda em subprocessos."""
    try:
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format
            if fmt not in DECODABLE_FORMATS:
                return sha, "", 0, 0, "", "", f"unsupported_format:{fmt}"
            when, clock = _exif_time(img)
            img.load()  # decodifica tudo: detecta arquivos truncados
            return sha, _dhash(img), img.width, img.height, when, clock, None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return "", "", 0, 0, "", "", f"unreadable:{type(exc).__name__}"


def inspect_images(source: Path, images: list[ImageInfo], workers: int | None = None) -> None:
    say("prepare_validating", n=len(images))
    paths = [source / im.path for im in images]
    # "spawn" evita fork() de um processo com threads (ex.: TensorFlow já carregado num notebook)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        results = []
        with progress.bar(len(paths), t("progress_images"), unit="img") as pbar:
            for res in pool.map(_inspect_one, paths, chunksize=16):
                results.append(res)
                pbar.update(1)
    for im, (sha, dh, w, h, when, clock, err) in zip(images, results, strict=True):
        im.sha256, im.dhash, im.width, im.height, im.error = sha, dh, w, h, err
        im.captured_at, im.clock = when, clock
        if not when:
            im.captured_at, im.clock = filename_time(im.path)


# ---------------------------------------------------------------------------
# Duplicatas e grupos
# ---------------------------------------------------------------------------


def resolve_exact_duplicates(images: list[ImageInfo]) -> list[tuple[ImageInfo, str]]:
    """Marca duplicatas exatas (mesmo SHA-256). Mesma classe: mantém a primeira.
    Classes diferentes: exclui todas (rótulo contraditório)."""
    excluded: list[tuple[ImageInfo, str]] = []
    by_hash: dict[str, list[ImageInfo]] = defaultdict(list)
    for im in images:
        if im.error is None:
            by_hash[im.sha256].append(im)
    for same in by_hash.values():
        if len(same) < 2:
            continue
        if len({im.label for im in same}) > 1:
            for im in same:
                im.error = "label_conflict"
                excluded.append((im, im.error))
        else:
            for im in same[1:]:
                im.error = f"duplicate_of:{same[0].path}"
                excluded.append((im, im.error))
    return excluded


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(hashes: list[str], max_distance: int) -> list[tuple[int, int]]:
    """Pares (i, j) cuja distância de Hamming entre dHashes é <= max_distance.

    Comparação exaustiva vetorizada, O(n²): adequada até algumas dezenas de milhares
    de imagens.
    """
    if not hashes:
        return []
    bits = np.stack([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hashes])
    pairs = []
    for i in range(len(hashes) - 1):
        dist = np.bitwise_count(bits[i + 1 :] ^ bits[i]).sum(axis=1)
        for j in np.nonzero(dist <= max_distance)[0]:
            pairs.append((i, i + 1 + int(j)))
    return pairs


def burst_pairs(
    images: list[ImageInfo], sources: tuple[str, ...], max_gap: float
) -> list[tuple[int, int]]:
    """Pares de fotos consecutivas do mesmo relógio tiradas a até ``max_gap`` segundos.

    Fotos em rajada (mesma cena, frações de segundo) são quase idênticas e precisam
    ficar na mesma divisão.
    """
    by_clock: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for i, im in enumerate(images):
        if not im.captured_at:
            continue
        kind = "exif" if im.clock.startswith("exif:") else im.clock
        if kind in sources:
            ts = datetime.fromisoformat(im.captured_at).timestamp()
            by_clock[im.clock].append((ts, i))
    pairs = []
    for entries in by_clock.values():
        entries.sort()
        for (t0, a), (t1, b) in zip(entries, entries[1:], strict=False):
            if t1 - t0 <= max_gap:
                pairs.append((a, b))
    return pairs


def resolve_near_duplicate_conflicts(
    images: list[ImageInfo], max_distance: int
) -> list[tuple[ImageInfo, str]]:
    """Exclui cópias quase idênticas (dHash) que aparecem com rótulos diferentes:
    é a mesma foto com classificações contraditórias."""
    excluded: list[tuple[ImageInfo, str]] = []
    pairs = near_duplicate_pairs([im.dhash for im in images], max_distance)
    for a, b in pairs:
        if images[a].label != images[b].label:
            for im, other in ((images[a], images[b]), (images[b], images[a])):
                if im.error is None:
                    im.error = f"label_conflict_near:{other.path}"
                    excluded.append((im, im.error))
    return excluded


def assign_groups(images: list[ImageInfo], spec: DatasetSpec) -> dict[str, int]:
    """Define o grupo de cada imagem: regex/CSV (se houver), unidos às rajadas
    (horário de captura) e às cópias quase idênticas (dHash)."""
    stats = {"near_duplicate_links": 0, "burst_links": 0}
    base: list[str] = []
    if spec.group_regex:
        pattern = re.compile(spec.group_regex)
        nomatch = []
        for im in images:
            m = pattern.search(im.path)
            if m is None:
                nomatch.append(im.path)
                base.append(f"img:{im.sha256}")
            else:
                base.append(
                    "re:"
                    + (m.groupdict().get("group") or (m.group(1) if m.groups() else m.group(0)))
                )
        if nomatch:
            warn("prepare_group_nomatch", n=len(nomatch), example=nomatch[0])
    elif spec.group_csv:
        cfg = spec.group_csv
        with open(cfg["path"], newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        key_col, group_col = cfg.get("filename_column", "filename"), cfg["group_column"]
        mapping = {Path(r[key_col]).name: r[group_col] for r in rows if r.get(group_col)}
        missing = []
        for im in images:
            g = mapping.get(Path(im.path).name)
            if g is None:
                missing.append(im.path)
                base.append(f"img:{im.sha256}")
            else:
                base.append(f"csv:{g}")
        if missing:
            warn("prepare_group_csv_missing", n=len(missing), example=missing[0])
    else:
        base = [f"img:{im.sha256}" for im in images]

    uf = _UnionFind(len(images))
    first_of: dict[str, int] = {}
    for i, g in enumerate(base):
        uf.union(i, first_of.setdefault(g, i))
    if spec.time_grouping:
        pairs = burst_pairs(images, spec.time_sources, spec.time_max_gap_seconds)
        stats["burst_links"] = len(pairs)
        for a, b in pairs:
            uf.union(a, b)
    if spec.near_duplicates:
        pairs = near_duplicate_pairs([im.dhash for im in images], spec.near_duplicate_max_distance)
        stats["near_duplicate_links"] = len(pairs)
        for a, b in pairs:
            uf.union(a, b)

    # Nome do grupo = rótulo-base do representante (estável entre execuções)
    for i, im in enumerate(images):
        im.group = base[uf.find(i)]
    return stats


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(spec: DatasetSpec, out_root: Path, workers: int | None = None) -> Path:
    registry = load_registry(spec.labels)
    task = registry.task(spec.task)

    images, _ = scan(spec.source, task, spec.ignore_folders, registry.path.name)
    inspect_images(spec.source, images, workers)

    excluded: list[tuple[ImageInfo, str]] = [(im, im.error) for im in images if im.error]
    excluded += resolve_exact_duplicates(images)
    valid = [im for im in images if im.error is None]
    if spec.near_duplicates:
        excluded += resolve_near_duplicate_conflicts(valid, spec.near_duplicate_max_distance)
        valid = [im for im in valid if im.error is None]

    counts = Counter(im.label for im in valid)
    if spec.min_images_per_class:
        for label, n in sorted(counts.items()):
            if n < spec.min_images_per_class:
                for im in valid:
                    if im.label == label:
                        im.error = f"class_below_min:{n}<{spec.min_images_per_class}"
                        excluded.append((im, im.error))
        valid = [im for im in valid if im.error is None]
        counts = Counter(im.label for im in valid)

    if not valid:
        raise PlantpipeError("prepare_empty")
    classes = [cid for cid in task.class_ids if counts.get(cid)]
    for cid in task.class_ids:
        if cid not in classes:
            warn("prepare_missing_class", id=cid)
    if len(classes) < 2:
        raise PlantpipeError("prepare_too_few_classes", classes=", ".join(classes))

    group_stats = assign_groups(valid, spec)
    splits = stratified_group_split(
        [im.label for im in valid], [im.group for im in valid], spec.split, spec.seed
    )
    for im, s in zip(valid, splits, strict=True):
        im.split = s

    out = out_root / spec.name
    out.mkdir(parents=True, exist_ok=True)
    valid.sort(key=lambda im: (classes.index(im.label), im.path))
    _write_csv(out / "manifest.csv", [vars(im) for im in valid], MANIFEST_FIELDS)
    _write_csv(
        out / "excluded.csv",
        [{"path": im.path, "source_folder": im.source_folder, "reason": r} for im, r in excluded],
        ["path", "source_folder", "reason"],
    )
    if excluded:
        reasons = Counter(r.split(":")[0] for _, r in excluded)
        warn(
            "prepare_excluded",
            n=len(excluded),
            path=out / "excluded.csv",
            summary=", ".join(f"{k}={v}" for k, v in reasons.most_common()),
        )

    per_class = {
        cid: {s: sum(1 for im in valid if im.label == cid and im.split == s) for s in SPLITS}
        for cid in classes
    }
    n_groups = len({im.group for im in valid})
    meta = {
        "name": spec.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "plantpipe_version": __version__,
        "source": os.path.relpath(spec.source, out),
        "task": spec.task,
        "species": registry.species,
        "registry": {
            "path": os.path.relpath(registry.path, out),
            "sha256": registry.sha256,
        },
        "classes": classes,
        "counts": per_class,
        "totals": {s: sum(c[s] for c in per_class.values()) for s in SPLITS},
        "groups": {"n_groups": n_groups, **group_stats},
        "excluded": len(excluded),
        "manifest_sha256": hashlib.sha256((out / "manifest.csv").read_bytes()).hexdigest(),
        "spec": spec.raw,
        "spec_sha256": hashlib.sha256(spec.path.read_bytes()).hexdigest(),
    }
    (out / "dataset.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    say("prepare_done", name=spec.name, path=out)
    return out


def load_prepared(path: str | Path) -> tuple[dict[str, Any], list[dict[str, str]], Path]:
    """Carrega um dataset preparado: (metadados, linhas do manifesto, pasta de origem)."""
    path = Path(path)
    meta_path = path / "dataset.yaml"
    if not meta_path.is_file():
        raise PlantpipeError("file_not_found", path=meta_path)
    meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    with (path / "manifest.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return meta, rows, (path / meta["source"]).resolve()
