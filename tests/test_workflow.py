import io

import pytest
import yaml

from plantpipe import workflow
from plantpipe.i18n import PlantpipeError


@pytest.fixture
def project(tmp_path, monkeypatch, registry_file, make_image):
    """Projeto mínimo em tmp_path: dados, especificação e config de treino."""
    monkeypatch.chdir(tmp_path)
    for cls, base in (("Healthy Leaf", 0), ("Leaf Spot", 100), ("Ferrugem", 200)):
        for i in range(12):
            make_image(tmp_path / "data" / "raw" / "toy" / cls / f"{i}.png", seed=base + i)
    (tmp_path / "configs" / "datasets").mkdir(parents=True)
    (tmp_path / "configs" / "train").mkdir(parents=True)
    spec = {
        "name": "toy",
        "source": "data/raw/toy",
        "labels": str(registry_file),
        "task": "health",
        "split": {"train": 0.5, "val": 0.25, "test": 0.25, "seed": 0},
    }
    (tmp_path / "configs/datasets/toy.yaml").write_text(yaml.safe_dump(spec))
    cfg = {
        "name": "toy",
        "dataset": "data/prepared/toy",
        "dataset_spec": "configs/datasets/toy.yaml",
        "model": {"weights": None, "image_size": 32},
        "training": {
            "batch_size": 8,
            "mixed_precision": False,
            "stages": [
                {"name": "head", "epochs": 3, "learning_rate": 0.01, "trainable_from": None},
                {"name": "fine_tune", "epochs": 3, "learning_rate": 0.001, "trainable_from": 100},
            ],
        },
    }
    (tmp_path / "configs/train/toy.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def test_resolve_names(project):
    assert workflow.resolve_train_config("toy").name == "toy.yaml"
    with pytest.raises(PlantpipeError, match="toy"):
        workflow.resolve_train_config("nope")  # a mensagem lista os disponíveis
    with pytest.raises(PlantpipeError):
        workflow.resolve_run("toy")  # ainda não treinado


def test_dataset_status_tracks_spec_changes(project):
    from plantpipe.config import load_config

    cfg = load_config("configs/train/toy.yaml")
    spec = project / "configs/datasets/toy.yaml"
    assert workflow.dataset_status(project / "data/prepared/toy", spec) == "missing"
    workflow.ensure_dataset(cfg)
    assert workflow.dataset_status(project / "data/prepared/toy", spec) == "ready"
    spec.write_text(spec.read_text() + "min_images_per_class: 1\n")
    assert workflow.dataset_status(project / "data/prepared/toy", spec) == "stale"


def test_confirm(monkeypatch):
    class Tty(io.StringIO):
        def isatty(self):
            return True

    # sem terminal: segue sem perguntar
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert workflow.confirm("confirm_eval") is True
    # com terminal: Enter = sim, "n" = não, resposta inválida pergunta de novo
    for answers, expected in (("\n", True), ("n\n", False), ("talvez\nsim\n", True)):
        monkeypatch.setattr("sys.stdin", Tty(answers))
        assert workflow.confirm("confirm_eval") is expected
    monkeypatch.setattr("sys.stdin", Tty(""))
    assert workflow.confirm("confirm_eval", assume_yes=True) is True


@pytest.mark.slow
def test_run_quick_end_to_end(project):
    summary = workflow.run("toy", quick=True)
    assert summary["quick"] and summary["test"] is not None
    run_dir = project / summary["run_dir"]
    assert run_dir.parent.parent.name == workflow.QUICK_DIR  # runs/_quick/toy/<data>
    assert (run_dir / "eval" / "toy-test" / "metrics.json").is_file()
    history = (run_dir / "history.csv").read_text().splitlines()
    assert len(history) - 1 <= 3  # --quick: no máximo 2 + 1 épocas

    # execução rápida não conta como "último treino" do modelo
    with pytest.raises(PlantpipeError):
        workflow.resolve_run("toy")
    rows = workflow.list_models()
    assert rows == [{"name": "toy", "dataset": "ready", "run": None, "test_accuracy": None}]


@pytest.mark.slow
def test_run_stops_when_user_declines(project, monkeypatch):
    monkeypatch.setattr(workflow, "confirm", lambda key, *a, **k: key != "confirm_train")
    assert workflow.run("toy", quick=True) is None
    assert (project / "data/prepared/toy/dataset.yaml").is_file()  # dados preparados
    assert not (project / "runs").exists()  # mas sem treino
