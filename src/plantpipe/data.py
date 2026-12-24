"""Leitura de um dataset preparado como ``tf.data.Dataset``.

As imagens são decodificadas, convertidas para RGB e redimensionadas para
``image_size`` (bilinear, sem preservar proporção), com valores float32 em [0, 255].
Opcionalmente (``crop_to_alpha``), imagens com canal alfa — ex.: folhas recortadas
sobre fundo transparente — são antes cortadas no retângulo dos pixels visíveis,
preservando detalhes que se perderiam ao reduzir a imagem inteira. Esse é
exatamente o contrato de entrada do modelo exportado (ver model card).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from plantpipe.dataset import load_prepared


def _to_rgba(img: tf.Tensor) -> tf.Tensor:
    """Converte 1, 2, 3 ou 4 canais (uint8) para RGBA; sem alfa, o alfa é 255."""
    channels = tf.shape(img)[-1]
    opaque = tf.fill(tf.concat([tf.shape(img)[:-1], [1]], 0), tf.constant(255, img.dtype))

    def gray() -> tf.Tensor:
        return tf.concat([img[..., :1]] * 3 + [opaque], -1)

    def gray_alpha() -> tf.Tensor:
        return tf.concat([img[..., :1]] * 3 + [img[..., 1:2]], -1)

    def rgb() -> tf.Tensor:
        return tf.concat([img[..., :3], opaque], -1)

    return tf.switch_case(
        tf.clip_by_value(channels, 1, 4) - 1,
        branch_fns=[gray, gray_alpha, rgb, lambda: img[..., :4]],
    )


def crop_to_alpha(rgba: tf.Tensor, margin: float = 0.02) -> tf.Tensor:
    """Corta no retângulo dos pixels com alfa > 0 (com margem); devolve RGB."""
    coords = tf.where(rgba[..., 3] > 0)

    def crop() -> tf.Tensor:
        h, w = tf.shape(rgba)[0], tf.shape(rgba)[1]
        lo = tf.cast(tf.reduce_min(coords, 0), tf.int32)
        hi = tf.cast(tf.reduce_max(coords, 0), tf.int32) + 1
        pad = tf.cast(tf.cast(tf.maximum(hi - lo, 1), tf.float32) * margin, tf.int32)
        y0, x0 = tf.maximum(lo[0] - pad[0], 0), tf.maximum(lo[1] - pad[1], 0)
        y1, x1 = tf.minimum(hi[0] + pad[0], h), tf.minimum(hi[1] + pad[1], w)
        return rgba[y0:y1, x0:x1, :3]

    return tf.cond(tf.size(coords) > 0, crop, lambda: rgba[..., :3])


def decode_and_resize(path: tf.Tensor, image_size: int, crop_alpha: bool = False) -> tf.Tensor:
    raw = tf.io.read_file(path)
    if crop_alpha:
        img = tf.io.decode_image(raw, channels=0, expand_animations=False)
        img = crop_to_alpha(_to_rgba(img))
        img.set_shape([None, None, 3])
    else:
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
        crop_alpha: bool = False,
    ) -> tf.data.Dataset:
        paths, labels, _ = self.split(split)
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(
            lambda p, y: (decode_and_resize(p, image_size, crop_alpha), y),
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=True,
        )
        if cache:
            ds = ds.cache()  # imagens já reduzidas: ~0,6 MB cada a 224 px
        if shuffle:
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
