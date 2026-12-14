"""Download e extração de datasets descritos em ``configs/sources/<nome>.yaml``.

Fluxo por arquivo:
1. Se o marcador de extração existe (e o SHA-256 confere), nada é feito.
2. Se o arquivo compactado já está em disco (ex.: baixado manualmente), ele é usado.
3. Caso contrário, é baixado (Google Drive via gdown, ou URL HTTP) para ``*.part``
   e renomeado apenas ao final, evitando arquivos truncados.
4. O SHA-256 é verificado; a extração ocorre numa pasta temporária e é movida
   ao final, e só então o marcador é gravado.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from plantpipe.i18n import PlantpipeError, say, warn


@dataclass(frozen=True)
class SourceFile:
    filename: str
    sha256: str | None
    gdrive_id: str | None = None
    url: str | None = None

    @property
    def download_url(self) -> str | None:
        if self.gdrive_id:
            return f"https://drive.google.com/uc?id={self.gdrive_id}"
        return self.url


@dataclass(frozen=True)
class Source:
    name: str
    raw: dict[str, Any]
    files: tuple[SourceFile, ...]

    @property
    def landing_url(self) -> str:
        doi = self.raw.get("doi")
        return f"https://doi.org/{doi}" if doi else (self.raw.get("homepage") or "?")


def load_source(path: str | Path) -> Source:
    path = Path(path)
    if not path.is_file():
        raise PlantpipeError("file_not_found", path=path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PlantpipeError("invalid_yaml", path=path, detail=exc) from exc
    files = tuple(
        SourceFile(
            filename=f["filename"],
            sha256=f.get("sha256"),
            gdrive_id=f.get("gdrive_id"),
            url=f.get("url"),
        )
        for f in raw.get("files", [])
    )
    if not raw.get("name") or not files:
        raise PlantpipeError("invalid_yaml", path=path, detail="'name' e/and 'files'")
    return Source(name=raw["name"], raw=raw, files=files)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _marker(dest: Path, filename: str) -> Path:
    return dest / f".{filename}.extracted.json"


def _download(file: SourceFile, target: Path, source: Source) -> None:
    url = file.download_url
    part = target.with_name(target.name + ".part")
    say("download_start", file=file.filename)
    try:
        if url is None:
            raise RuntimeError("sem URL / no URL")
        if file.gdrive_id:
            import gdown

            if gdown.download(url, str(part), quiet=False, fuzzy=True) is None:
                raise RuntimeError("gdown")
        else:
            with urllib.request.urlopen(url) as resp, part.open("wb") as out:  # noqa: S310
                shutil.copyfileobj(resp, out)
    except Exception as exc:
        part.unlink(missing_ok=True)
        raise PlantpipeError(
            "download_failed",
            file=file.filename,
            detail=exc,
            url=source.landing_url,
            path=target,
        ) from exc
    part.rename(target)


def _extract(archive: Path, dest: Path) -> list[str]:
    tmp = dest / f".tmp-{archive.stem}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(tmp)  # zipfile já neutraliza caminhos absolutos e ".."
    tops = []
    for item in sorted(tmp.iterdir()):
        target = dest / item.name
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        item.rename(target)
        tops.append(item.name)
    tmp.rmdir()
    return tops


def fetch(source: Source, data_dir: Path, keep_archives: bool = True) -> Path:
    """Garante que todos os arquivos da fonte estejam baixados e extraídos."""
    dest = data_dir / "raw" / source.name
    dest.mkdir(parents=True, exist_ok=True)

    for file in source.files:
        archive = dest / file.filename
        marker = _marker(dest, file.filename)
        if marker.is_file():
            info = json.loads(marker.read_text(encoding="utf-8"))
            if not file.sha256 or info.get("sha256") == file.sha256:
                say("download_skip", file=file.filename)
                continue

        if archive.is_file():
            say("download_local", file=file.filename)
        else:
            _download(file, archive, source)

        actual = sha256_file(archive)
        if file.sha256 and actual != file.sha256:
            raise PlantpipeError(
                "checksum_mismatch", file=file.filename, expected=file.sha256, actual=actual
            )
        if not file.sha256:
            warn("checksum_unset", file=file.filename, actual=actual)

        say("extract_start", file=file.filename)
        tops = _extract(archive, dest)
        marker.write_text(
            json.dumps({"sha256": actual, "contents": tops}, indent=2), encoding="utf-8"
        )
        if not keep_archives:
            archive.unlink()

    say("download_done", path=dest)
    return dest
