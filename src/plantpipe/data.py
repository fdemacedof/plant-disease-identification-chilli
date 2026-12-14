"""Leitura de um dataset preparado como ``tf.data.Dataset``.

As imagens são decodificadas, convertidas para RGB e redimensionadas para
``image_size`` (bilinear, sem preservar proporção), com valores float32 em [0, 255].
Esse é exatamente o contrato de entrada do modelo exportado (ver model card).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from plantpipe.dataset import load_prepared


def decode_and_resize(path: tf.Tensor, image_size: int) -> tf.Tensor:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, (image_size, image_size), method="bilinear")
    return tf.cast(img, tf.float32)


class PreparedDataset:
    """Manifesto + metadados de um dataset preparado, com acesso por divisão."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.meta, self.rows, self.source = load_prepared(self.path)
        self.classes: list[str] = list(self.meta["classes"])
        self._index = {c: i for i, c in enumerate(self.classes)}

    def split(self, name: str) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
        rows = [r for r in self.rows if r["split"] == name]
        paths = [str(self.source / r["path"]) for r in rows]
        labels = np.array([self._index[r["label"]] for r in rows], dtype=np.int32)
        return paths, labels, rows

    def class_weights(self) -> dict[int, float]:
        """Pesos "balanced": n_total / (n_classes * n_classe), calculados no treino."""
        _, labels, _ = self.split("train")
        counts = np.bincount(labels, minlength=len(self.classes))
        total, k = counts.sum(), len(self.classes)
        return {i: float(total / (k * c)) if c else 0.0 for i, c in enumerate(counts)}

    def tf_dataset(
        self,
        split: str,
        image_size: int,
        batch_size: int,
        shuffle: bool,
        seed: int,
        cache: bool = True,
    ) -> tf.data.Dataset:
        paths, labels, _ = self.split(split)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(
            lambda p, y: (decode_and_resize(p, image_size), y),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
        if cache:
            ds = ds.cache()  # imagens já reduzidas: ~0,6 MB cada a 224 px
        if shuffle:
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
