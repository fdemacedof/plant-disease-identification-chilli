import hashlib
import zipfile

import pytest
import yaml

from plantpipe import i18n
from plantpipe.i18n import PlantpipeError, t
from plantpipe.sources import fetch, load_source


def make_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Dataset/ClassA/a.txt", "a")
        zf.writestr("Dataset/ClassB/b.txt", "b")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source(tmp_path, sha=None):
    cfg = {"name": "toy", "doi": "10.0/x", "files": [{"filename": "data.zip", "sha256": sha}]}
    path = tmp_path / "source.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return load_source(path)


def test_uses_local_archive_and_skips_second_time(tmp_path, capsys):
    raw = tmp_path / "data" / "raw" / "toy"
    raw.mkdir(parents=True)
    sha = make_zip(raw / "data.zip")
    source = write_source(tmp_path, sha)

    dest = fetch(source, tmp_path / "data")
    assert (dest / "Dataset" / "ClassA" / "a.txt").read_text() == "a"
    assert (dest / ".data.zip.extracted.json").is_file()

    (raw / "data.zip").unlink()  # sem o zip, a segunda execução não deve baixar de novo
    fetch(source, tmp_path / "data")
    assert "já extraído" in capsys.readouterr().out


def test_checksum_mismatch(tmp_path):
    raw = tmp_path / "data" / "raw" / "toy"
    raw.mkdir(parents=True)
    make_zip(raw / "data.zip")
    with pytest.raises(PlantpipeError, match="SHA-256"):
        fetch(write_source(tmp_path, "0" * 64), tmp_path / "data")


def test_missing_archive_without_url_explains_manual_download(tmp_path):
    with pytest.raises(PlantpipeError) as exc:
        fetch(write_source(tmp_path), tmp_path / "data")
    assert "doi.org/10.0/x" in str(exc.value)
    assert not list((tmp_path / "data" / "raw" / "toy").glob("*.part"))


def test_language_resolution(monkeypatch):
    assert t("download_start", file="x") == "Baixando x..."
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    assert t("download_start", file="x") == "Downloading x..."
    monkeypatch.setenv("PLANTPIPE_LANG", "pt")
    assert t("download_start", file="x") == "Baixando x..."
    i18n.set_language("en")
    assert t("download_start", file="x") == "Downloading x..."


def test_every_message_has_both_languages():
    for key, entry in i18n._MESSAGES.items():
        assert set(entry) == {"pt_BR", "en"}, key
