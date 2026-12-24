import json

import pytest
import yaml

from plantpipe.config import apply_override, load_config
from plantpipe.dataset import load_spec, prepare
from plantpipe.i18n import PlantpipeError


def write_config(tmp_path, **extra):
    cfg = {"name": "toy", "dataset": str(tmp_path / "prepared" / "toy"), **extra}
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_defaults_and_overrides(tmp_path):
    path = write_config(tmp_path, model={"dropout": 0.5})
    cfg = load_config(path, ["training.batch_size=8", "augmentation.flip=null"])
    assert cfg["model"]["dropout"] == 0.5
    assert cfg["model"]["backbone"] == "mobilenet_v2"  # padrão mantido
    assert cfg["training"]["batch_size"] == 8
    assert cfg["augmentation"]["flip"] is None


@pytest.mark.parametrize("bad", ["no_equals", "missing.parent.key=1"])
def test_invalid_override(tmp_path, bad):
    cfg = load_config(write_config(tmp_path))
    with pytest.raises(PlantpipeError):
        apply_override(cfg, bad)


def test_invalid_class_weights(tmp_path):
    with pytest.raises(PlantpipeError):
        load_config(write_config(tmp_path), ["training.class_weights=inverse"])


@pytest.fixture
def toy_dataset(tmp_path, registry_file, make_image):
    src = tmp_path / "src"
    for cls, base in (("Healthy Leaf", 0), ("Leaf Spot", 100), ("Ferrugem", 200)):
        for i in range(12):
            make_image(src / cls / f"{i}.png", seed=base + i)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "name": "toy",
                "source": str(src),
                "labels": str(registry_file),
                "task": "health",
                "split": {"train": 0.5, "val": 0.25, "test": 0.25, "seed": 0},
            }
        )
    )
    return prepare(load_spec(spec_path), tmp_path / "prepared", workers=1)


@pytest.mark.slow
def test_train_end_to_end(tmp_path, toy_dataset):
    import keras

    from plantpipe.train import train

    path = write_config(tmp_path, output_dir=str(tmp_path / "runs"))
    cfg = load_config(
        path,
        [
            "model.weights=null",
            "model.image_size=32",
            "training.batch_size=8",
            "training.mixed_precision=false",
            "training.stages=[{name: head, epochs: 2, learning_rate: 0.01, trainable_from: null},"
            " {name: fine_tune, epochs: 1, learning_rate: 0.001, trainable_from: 100}]",
        ],
    )
    run = train(cfg)

    assert {p.name for p in run.iterdir()} == {
        "config.yaml",
        "environment.json",
        "history.csv",
        "model.keras",
        "model_card.json",
        "eval",
    }
    card = json.loads((run / "model_card.json").read_text())
    assert [c["id"] for c in card["classes"]] == ["healthy", "leaf_spot", "rust"]
    assert [c["index"] for c in card["classes"]] == [0, 1, 2]
    assert card["input"]["shape"] == [32, 32, 3]
    assert 1 <= card["metrics"]["selection"]["best_epoch"] <= 3
    test = card["metrics"]["test"]  # avaliação automática ao fim do treino
    assert 0 <= test["accuracy"] <= 1
    assert test["ci95"]["accuracy"][0] <= test["accuracy"] <= test["ci95"]["accuracy"][1]
    eval_dir = run / "eval" / "toy-test"
    for name in ("metrics.json", "per_class.csv", "confusion_matrix.csv", "confusion_matrix.png"):
        assert (eval_dir / name).is_file()

    history = (run / "history.csv").read_text().splitlines()
    assert history[0].startswith("epoch,stage")
    assert [line.split(",")[0] for line in history[1:]] == ["1", "2", "3"]  # épocas contínuas

    model = keras.models.load_model(run / "model.keras")
    assert model.output_shape == (None, 3)
    assert model.dtype_policy.name == "float32"

    from plantpipe.predict import Predictor

    images = sorted((tmp_path / "src" / "Ferrugem").glob("*.png"))[:3]
    results = Predictor(run).predict(images, top_k=2)
    assert len(results) == 3
    for r in results:
        assert r["class_id"] in {"healthy", "leaf_spot", "rust"}
        assert set(r["name"]) == {"pt_BR", "en"}
        assert len(r["top"]) == 2 and r["top"][0]["probability"] == r["confidence"]


@pytest.mark.slow
def test_evaluate_other_dataset(tmp_path, toy_dataset, registry_file, make_image):
    from plantpipe.evaluate import evaluate
    from plantpipe.train import train

    cfg = load_config(
        write_config(tmp_path, output_dir=str(tmp_path / "runs")),
        [
            "model.weights=null",
            "model.image_size=32",
            "training.mixed_precision=false",
            "evaluate_after_training=false",
            "training.stages=[{name: head, epochs: 1, learning_rate: 0.01, trainable_from: null}]",
        ],
    )
    run = train(cfg)
    assert not (run / "eval").exists()

    # Dataset "externo" só com 2 das 3 classes, em outra ordem
    src = tmp_path / "ext"
    for cls, base in (("Ferrugem", 500), ("Healthy Leaf", 600)):
        for i in range(8):
            make_image(src / cls / f"{i}.png", seed=base + i)
    spec = tmp_path / "ext.yaml"
    spec.write_text(
        yaml.safe_dump(
            {
                "name": "ext",
                "source": str(src),
                "labels": str(registry_file),
                "task": "health",
                "split": {"train": 0.5, "val": 0.25, "test": 0.25, "seed": 0},
            }
        )
    )
    ext = prepare(load_spec(spec), tmp_path / "prepared", workers=1)
    report = evaluate(run, ext, split="test")
    assert report["dataset"] == "ext" and report["n_images"] == 4
    assert [c["class"] for c in report["per_class"]] == ["healthy", "leaf_spot", "rust"]
    card = json.loads((run / "model_card.json").read_text())
    assert "test" not in card["metrics"]  # dataset externo não altera o model card


def test_group_bootstrap_ci_reflects_correlated_errors():
    """Com erros correlacionados dentro dos grupos (rajadas: o modelo acerta ou erra
    todas as fotos da mesma folha), o IC por grupo deve ser mais largo que o IC que
    trata cada imagem como independente."""
    import numpy as np

    from plantpipe.evaluate import group_bootstrap_ci

    rng = np.random.default_rng(0)
    n, size = 200, 20
    y = rng.integers(0, 2, n)
    group_wrong = rng.random(n // size) < 0.15
    pred = np.array([1 - y[i] if group_wrong[i // size] else y[i] for i in range(n)])
    many = group_bootstrap_ci(y, pred, [str(i) for i in range(n)], 2, n=300)
    few = group_bootstrap_ci(y, pred, [str(i // size) for i in range(n)], 2, n=300)
    width = lambda ci: ci["accuracy"][1] - ci["accuracy"][0]  # noqa: E731
    assert many["n_groups"] == 200 and few["n_groups"] == 10
    assert width(few) > width(many)
