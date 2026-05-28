import hashlib
import zipfile

import pytest

from likeness_metrics import cli, weights
from likeness_metrics.weights import Weight


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path / "cache"))
    blob = tmp_path / "model.bin"
    blob.write_bytes(b"weights")
    archive = tmp_path / "pack.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("inner/a.onnx", b"onnx")
    digest = hashlib.sha256(b"weights").hexdigest()
    common = dict(licence="test", licence_url="-", commercial=True, used_by="tests")
    return {
        "file": Weight("file", blob.as_uri(), sha256=digest[:8], **common),
        "bad": Weight("bad", blob.as_uri(), sha256="00000000", **common),
        "zip": Weight("zip", archive.as_uri(), extract=True, **common),
    }


def test_fetch_verifies_and_records(registry):
    with pytest.raises(FileNotFoundError, match="weights fetch file"):
        weights.path("file", registry)
    with pytest.raises(PermissionError):
        weights.fetch("file", registry=registry)
    p = weights.fetch("file", accept_licence=True, registry=registry)
    assert p.read_bytes() == b"weights" and weights.path("file", registry) == p
    assert (p.parent / "accepted.json").exists()
    with pytest.raises(ValueError, match="mismatch"):
        weights.fetch("bad", accept_licence=True, registry=registry)
    assert not (weights.home() / "bad" / "model.bin").exists()


def test_unpinned_archive(registry):
    with pytest.raises(ValueError, match="pinned"):
        weights.fetch("zip", accept_licence=True, registry=registry)
    p = weights.fetch("zip", accept_licence=True, allow_unpinned=True, registry=registry)
    assert (p / "inner" / "a.onnx").read_bytes() == b"onnx"


def test_registry_entries_are_complete():
    for w in weights.REGISTRY.values():
        assert w.url.startswith("https://") and w.licence and w.licence_url and w.used_by


def test_cli_list(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path))
    cli.main(["weights", "list"])
    out = capsys.readouterr().out
    assert "arcface-buffalo-l" in out and "NON-COMMERCIAL" in out and "not fetched" in out
