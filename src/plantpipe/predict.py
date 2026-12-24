"""Inferência com um modelo exportado, seguindo o contrato do ``model_card.json``.

Uso em Python (ex.: no projeto que consome os modelos)::

    from plantpipe.predict import Predictor

    clf = Predictor("runs/capsicum_annuum_health/20261214-135459")
    for r in clf.predict(["foto1.jpg", "foto2.jpg"]):
        print(r["path"], r["class_id"], r["name"]["pt_BR"], r["confidence"])
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


class Predictor:
    def __init__(self, run_dir: str | Path) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras

        run_dir = Path(run_dir)
        self.card: dict[str, Any] = json.loads(
            (run_dir / "model_card.json").read_text(encoding="utf-8")
        )
        self.model = keras.models.load_model(run_dir / "model.keras")
        self.size = int(self.card["input"]["shape"][0])
        self.crop_alpha = bool(self.card["input"].get("crop_to_alpha", False))
        self.classes: list[dict[str, Any]] = self.card["classes"]

    def load_image(self, path: str | Path) -> np.ndarray:
        """Lê e redimensiona exatamente como no treino (RGB, bilinear, [0, 255],
        recorte pelo canal alfa se o modelo foi treinado assim)."""
        import tensorflow as tf

        from plantpipe.data import decode_and_resize

        return decode_and_resize(tf.constant(str(path)), self.size, self.crop_alpha).numpy()

    def predict(
        self, paths: list[str | Path], top_k: int = 3, batch_size: int = 32
    ) -> list[dict[str, Any]]:
        results = []
        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            batch = np.stack([self.load_image(p) for p in chunk])
            probs = self.model.predict(batch, verbose=0)
            for path, p in zip(chunk, probs, strict=True):
                order = np.argsort(-p)[:top_k]
                best = self.classes[int(order[0])]
                results.append(
                    {
                        "path": str(path),
                        "class_id": best["id"],
                        "name": best["name"],
                        "confidence": float(p[order[0]]),
                        "top": [
                            {"class_id": self.classes[int(i)]["id"], "probability": float(p[i])}
                            for i in order
                        ],
                    }
                )
        return results
