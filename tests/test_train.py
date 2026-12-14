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
    }
    card = json.loads((run / "model_card.json").read_text())
    assert [c["id"] for c in card["classes"]] == ["healthy", "leaf_spot", "rust"]
    assert [c["index"] for c in card["classes"]] == [0, 1, 2]
    assert card["input"]["shape"] == [32, 32, 3]
    assert 1 <= card["metrics"]["selection"]["best_epoch"] <= 3

    history = (run / "history.csv").read_text().splitlines()
    assert history[0].startswith("epoch,stage")
    assert [line.split(",")[0] for line in history[1:]] == ["1", "2", "3"]  # épocas contínuas

    model = keras.models.load_model(run / "model.keras")
    assert model.output_shape == (None, 3)
    assert model.dtype_policy.name == "float32"
