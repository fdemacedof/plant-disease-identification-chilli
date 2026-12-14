import pytest

from plantpipe.i18n import PlantpipeError
from plantpipe.registry import load_registry, normalize_name


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("White spot", "white spot"),
        ("White_Spot", "white spot"),
        ("white-spot ", "white spot"),
        ("Míldio", "mildio"),
        ("Downy__Mildew", "downy mildew"),
    ],
)
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_match_by_id_name_and_alias(registry_file):
    task = load_registry(registry_file).task("health")
    assert task.class_ids == ["healthy", "leaf_spot", "rust"]
    assert task.match("Healthy_Leaf") == "healthy"
    assert task.match("leaf-spot") == "leaf_spot"
    assert task.match("Leaf_Spott") == "leaf_spot"  # alias com erro de digitação
    assert task.match("Ferrugem") == "rust"  # nome em pt_BR
    assert task.match("Powdery mildew") is None


def test_suggest_is_only_a_hint(registry_file):
    task = load_registry(registry_file).task("health")
    assert task.match("Leaf Spots") is None
    assert task.suggest("Leaf Spots") == "leaf_spot"


def test_unknown_task(registry_file):
    with pytest.raises(PlantpipeError, match="phenology"):
        load_registry(registry_file).task("phenology")


def test_ambiguous_alias_rejected(tmp_path, registry_file):
    text = registry_file.read_text().replace("aliases: []", "aliases: [Leaf Spot]")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text)
    with pytest.raises(PlantpipeError, match="ambíguo"):
        load_registry(bad)


def test_invalid_id_rejected(tmp_path, registry_file):
    bad = tmp_path / "bad.yaml"
    bad.write_text(registry_file.read_text().replace("id: rust", "id: Rust-1"))
    with pytest.raises(PlantpipeError, match="id"):
        load_registry(bad)


def test_missing_translation_rejected(tmp_path, registry_file):
    bad = tmp_path / "bad.yaml"
    bad.write_text(registry_file.read_text().replace(", en: Rust}", "}"))
    with pytest.raises(PlantpipeError, match="pt_BR e en"):
        load_registry(bad)


def test_project_registries_load():
    from pathlib import Path

    files = sorted(Path(__file__).parents[1].joinpath("labels").glob("*.yaml"))
    assert files
    for path in files:
        reg = load_registry(path)
        assert reg.species["ids"]["gbif"]
        assert reg.tasks
