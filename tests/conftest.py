from __future__ import annotations

import textwrap
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image

from plantpipe import i18n


@pytest.fixture(autouse=True)
def _portuguese(monkeypatch):
    """Testes rodam em pt-BR por padrão, independente do ambiente."""
    monkeypatch.delenv("PLANTPIPE_LANG", raising=False)
    monkeypatch.setenv("LANG", "pt_BR.UTF-8")
    i18n.set_language(None)
    yield
    i18n.set_language(None)


REGISTRY = textwrap.dedent(
    """
    schema_version: 1
    species:
      scientific_name: Planta testis L.
      common_name: {pt_BR: Planta, en: Plant}
    tasks:
      health:
        description: {pt_BR: Saúde, en: Health}
        classes:
          - id: healthy
            category: healthy
            name: {pt_BR: Sadia, en: Healthy}
            aliases: [Healthy Leaf]
          - id: leaf_spot
            category: biotic
            name: {pt_BR: Mancha, en: Leaf spot}
            aliases: [Leaf Spot, Leaf_Spott]
          - id: rust
            category: biotic
            name: {pt_BR: Ferrugem, en: Rust}
            aliases: []
    """
)


@pytest.fixture
def registry_file(tmp_path: Path) -> Path:
    path = tmp_path / "labels.yaml"
    path.write_text(REGISTRY, encoding="utf-8")
    return path


def random_image(seed: int, size: int = 64) -> Image.Image:
    """Imagem aleatória: duas sementes diferentes geram imagens sem semelhança."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((size, size), Image.Resampling.BICUBIC)


def save_jpeg_with_time(img: Image.Image, path: Path, when: datetime, model: str = "Cam") -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Model] = model
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    ifd[ExifTags.Base.DateTimeOriginal] = when.strftime("%Y:%m:%d %H:%M:%S")
    ifd[ExifTags.Base.SubsecTimeOriginal] = f"{when.microsecond // 1000:03d}"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=95, exif=exif)


@pytest.fixture
def make_image():
    def _make(path: Path, seed: int, fmt: str = "PNG") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        random_image(seed).save(path, fmt)
        return path

    return _make


@pytest.fixture
def t0() -> datetime:
    return datetime(2025, 1, 18, 16, 0, 0)


__all__ = ["save_jpeg_with_time", "random_image", "timedelta"]
