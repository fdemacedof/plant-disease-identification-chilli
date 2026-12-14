"""Construção do modelo: aumento de dados + pré-processamento + backbone + cabeça.

O pré-processamento faz parte do modelo, então o modelo exportado recebe imagens
RGB float32 em [0, 255] e devolve probabilidades (softmax). As camadas de aumento
só atuam no treino.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import keras
from keras import layers

from plantpipe.i18n import PlantpipeError


@dataclass(frozen=True)
class Backbone:
    build: Callable[..., keras.Model]
    # Camadas que convertem [0, 255] para a escala esperada pelo backbone
    preprocess: Callable[[], list[layers.Layer]]


def _scale_minus1_1() -> list[layers.Layer]:
    # Equivale a mobilenet_v2.preprocess_input, mas serializável sem código customizado
    return [layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")]


BACKBONES: dict[str, Backbone] = {
    "mobilenet_v2": Backbone(keras.applications.MobileNetV2, _scale_minus1_1),
    # Os modelos abaixo já incluem a própria normalização de [0, 255]
    "mobilenet_v3_small": Backbone(keras.applications.MobileNetV3Small, list),
    "mobilenet_v3_large": Backbone(keras.applications.MobileNetV3Large, list),
    "efficientnet_b0": Backbone(keras.applications.EfficientNetB0, list),
}


def augmentation_layers(cfg: dict[str, Any], seed: int) -> list[layers.Layer]:
    out: list[layers.Layer] = []
    if cfg.get("flip"):
        out.append(layers.RandomFlip(cfg["flip"], seed=seed))
    if cfg.get("rotation"):
        out.append(layers.RandomRotation(cfg["rotation"], seed=seed))
    if cfg.get("zoom"):
        out.append(layers.RandomZoom(cfg["zoom"], seed=seed))
    if cfg.get("contrast"):
        out.append(layers.RandomContrast(cfg["contrast"], seed=seed))
    if cfg.get("brightness"):
        out.append(layers.RandomBrightness(cfg["brightness"], value_range=(0, 255), seed=seed))
    return out


def build_model(cfg: dict[str, Any], n_classes: int) -> tuple[keras.Model, keras.Model]:
    """Retorna (modelo completo, backbone)."""
    mcfg = cfg["model"]
    if mcfg["backbone"] not in BACKBONES:
        raise PlantpipeError(
            "unknown_backbone", name=mcfg["backbone"], available=", ".join(BACKBONES)
        )
    spec = BACKBONES[mcfg["backbone"]]
    size = int(mcfg["image_size"])

    backbone = spec.build(
        input_shape=(size, size, 3), include_top=False, weights=mcfg.get("weights")
    )
    backbone.trainable = False

    inputs = keras.Input(shape=(size, size, 3), name="image")
    x = inputs
    for layer in augmentation_layers(cfg["augmentation"], cfg["seed"]):
        x = layer(x)
    for layer in spec.preprocess():
        x = layer(x)
    # training=False mantém o BatchNorm em modo de inferência também no fine-tuning
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    x = layers.Dropout(mcfg["dropout"], name="dropout")(x)
    # float32 na saída para estabilidade numérica com precisão mista
    outputs = layers.Dense(n_classes, activation="softmax", dtype="float32", name="probs")(x)
    return keras.Model(inputs, outputs, name=f"{cfg['name']}"), backbone


def set_trainable_from(backbone: keras.Model, trainable_from: int | None) -> None:
    """``None`` congela o backbone; ``k`` treina as camadas a partir do índice ``k``.

    Camadas BatchNormalization ficam sempre congeladas.
    """
    if trainable_from is None:
        backbone.trainable = False
        return
    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= trainable_from and not isinstance(layer, layers.BatchNormalization)
