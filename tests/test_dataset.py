import csv
import shutil
from datetime import timedelta

import pytest
import yaml
from conftest import random_image, save_jpeg_with_time
from PIL import Image

from plantpipe.dataset import filename_time, load_prepared, load_spec, prepare
from plantpipe.i18n import PlantpipeError


def write_spec(tmp_path, registry_file, source, **extra):
    spec = {
        "name": "toy",
        "source": str(source),
        "labels": str(registry_file),
        "task": "health",
        "split": {"train": 0.6, "val": 0.2, "test": 0.2, "seed": 0},
        **extra,
    }
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec))
    return load_spec(path)


def read_manifest(out):
    with (out / "manifest.csv").open() as fh:
        return list(csv.DictReader(fh))


def read_excluded(out):
    with (out / "excluded.csv").open() as fh:
        return {r["path"]: r["reason"] for r in csv.DictReader(fh)}


@pytest.fixture
def source(tmp_path, make_image, t0):
    src = tmp_path / "src"
    # Pastas com nomes originais variados e aninhamento
    for i in range(10):
        make_image(src / "Healthy Leaf" / f"h{i}.png", seed=100 + i)
    for i in range(10):
        make_image(src / "nested" / "Leaf_Spot" / f"s{i}.png", seed=200 + i)
    for i in range(10):
        make_image(src / "Ferrugem" / f"r{i}.png", seed=300 + i)
    # Rajada: 3 fotos com 0,2 s de intervalo (mesma câmera) + 1 foto 60 s depois
    for k, dt in enumerate([0, 0.2, 0.4, 60]):
        save_jpeg_with_time(
            random_image(400 + k), src / "Ferrugem" / f"burst{k}.jpg", t0 + timedelta(seconds=dt)
        )
    # Cópia exata na mesma classe -> duplicata; em outra classe -> conflito
    shutil.copy(src / "Healthy Leaf" / "h0.png", src / "Healthy Leaf" / "h0_copy.png")
    shutil.copy(src / "Healthy Leaf" / "h1.png", src / "Ferrugem" / "h1_as_rust.png")
    # Cópia quase idêntica (reencodada em JPEG) com rótulo diferente -> conflito
    Image.open(src / "Healthy Leaf" / "h2.png").save(src / "Ferrugem" / "h2_rust.jpg", quality=90)
    # Arquivo corrompido e arquivo que não é imagem
    (src / "Ferrugem" / "broken.png").write_bytes(b"\x89PNG not really")
    (src / "Ferrugem" / "notes.txt").write_text("x")
    return src


def test_prepare_end_to_end(tmp_path, registry_file, source):
    spec = write_spec(tmp_path, registry_file, source)
    out = prepare(spec, tmp_path / "prepared", workers=1)

    meta, rows, src = load_prepared(out)
    assert src == source.resolve()
    assert meta["classes"] == ["healthy", "leaf_spot", "rust"]  # ordem do registro
    assert {r["label"] for r in rows} == set(meta["classes"])

    excluded = read_excluded(out)
    assert excluded["Healthy Leaf/h0_copy.png"].startswith("duplicate_of:")
    assert excluded["Healthy Leaf/h1.png"] == "label_conflict"
    assert excluded["Ferrugem/h1_as_rust.png"] == "label_conflict"
    assert excluded["Ferrugem/h2_rust.jpg"].startswith("label_conflict_near:")
    assert excluded["Healthy Leaf/h2.png"].startswith("label_conflict_near:")
    assert excluded["Ferrugem/broken.png"].startswith("unreadable")
    assert all(not p.endswith(".txt") for p in [r["path"] for r in rows])

    by_path = {r["path"]: r for r in rows}
    burst = [by_path[f"Ferrugem/burst{k}.jpg"] for k in range(4)]
    assert burst[0]["clock"] == "exif:Cam"
    assert burst[0]["group"] == burst[1]["group"] == burst[2]["group"]
    assert burst[0]["split"] == burst[1]["split"] == burst[2]["split"]
    assert burst[3]["group"] != burst[0]["group"]

    assert sum(meta["totals"].values()) == len(rows)
    assert meta["counts"]["leaf_spot"]["train"] >= 1


def test_prepare_is_reproducible(tmp_path, registry_file, source):
    spec = write_spec(tmp_path, registry_file, source)
    out1 = prepare(spec, tmp_path / "p1", workers=1)
    out2 = prepare(spec, tmp_path / "p2", workers=1)
    assert (out1 / "manifest.csv").read_bytes() == (out2 / "manifest.csv").read_bytes()


def test_unmatched_folder_fails_with_suggestion(tmp_path, registry_file, source, make_image):
    make_image(source / "Leaf Spots" / "x.png", seed=999)
    spec = write_spec(tmp_path, registry_file, source)
    with pytest.raises(PlantpipeError) as exc:
        prepare(spec, tmp_path / "prepared", workers=1)
    assert "Leaf Spots" in str(exc.value) and "leaf_spot" in str(exc.value)


def test_ignore_folders_and_min_images(tmp_path, registry_file, source, make_image):
    make_image(source / "Unknown stuff" / "x.png", seed=999)
    spec = write_spec(
        tmp_path,
        registry_file,
        source,
        ignore_folders=["unknown_stuff"],
        min_images_per_class=9,
    )
    out = prepare(spec, tmp_path / "prepared", workers=1)
    meta, rows, _ = load_prepared(out)
    # healthy fica com 7 válidas (1 duplicata e 2 conflitos excluídos) e sai; as demais ficam
    assert meta["classes"] == ["leaf_spot", "rust"]
    assert all("unknown" not in r["path"].lower() for r in rows)
    assert any(r.startswith("class_below_min") for r in read_excluded(out).values())

    spec.min_images_per_class = 11  # sobraria só uma classe -> erro explícito
    with pytest.raises(PlantpipeError, match="2 classes"):
        prepare(spec, tmp_path / "prepared2", workers=1)


def test_group_regex(tmp_path, registry_file, make_image):
    src = tmp_path / "src"
    for cls in ("Healthy Leaf", "Leaf Spot"):
        for cam in range(6):
            for k in range(3):
                make_image(src / cls / f"cam{cam}_{k}.png", seed=hash((cls, cam, k)) % 10**6)
    spec = write_spec(tmp_path, registry_file, src, groups={"regex": r"/(?P<group>cam\d+)_"})
    out = prepare(spec, tmp_path / "prepared", workers=1)
    _, rows, _ = load_prepared(out)
    split_of = {}
    for r in rows:
        key = (r["label"], r["path"].split("/")[1].split("_")[0])
        assert split_of.setdefault(key, r["split"]) == r["split"]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("IMG_20241026_112923.png", ("2024-10-26T11:29:23", "filename")),
        ("IMG-20241101-170648(1).png", ("2024-11-01T17:06:48", "filename")),
        ("1730294737307.png", ("2024-10-30T13:25:37.307000", "filename_epoch_ms")),
        ("IMG-20241030-WA0079.jpg", ("", "")),
        ("leaf.png", ("", "")),
    ],
)
def test_filename_time(name, expected):
    assert filename_time(name) == expected
