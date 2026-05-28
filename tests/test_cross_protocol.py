"""cross-reenact-v1 end to end on real frames (an INSTA subject plus another person); skipped without them."""

import shutil
from pathlib import Path

import pytest
from conftest import INSTA, OTHER_FACE, needs_weights

from likeness_metrics import Report, cli

OTHER = Path(OTHER_FACE)


@pytest.fixture
def setup(tmp_path):
    needs_weights("mediapipe-face-landmarker", "arcface-buffalo-l", "inception-fid", "clip-vit-l-14-336")
    pytest.importorskip("mediapipe")
    if not Path(INSTA).exists() or not OTHER.exists():
        pytest.skip("test footage not on this machine")
    driver, same, other, real = (tmp_path / d for d in ("driver", "same", "other", "real"))
    for d in (driver, same, other, real):
        d.mkdir()
    others = sorted(OTHER.glob("*.png"))[:3]
    for i, n in enumerate([1000, 1100, 1200]):
        f = Path(INSTA) / f"{n:05d}.png"
        shutil.copy(f, driver / f.name)
        shutil.copy(f, same / f.name)  # a perfect avatar reproduces the driving frame
        shutil.copy(others[i], other / f.name)  # a broken one shows someone else
    for n in range(100, 106):
        shutil.copy(Path(INSTA) / f"{n:05d}.png", real)
    return tmp_path


def run(tmp, renders, out):
    cli.main(["eval", "cross-reenact-v1", "--renders", str(tmp / renders), "--driver", str(tmp / "driver"),
              "--source", str(Path(INSTA) / "00000.png"), "--real", str(tmp / "real"), "--method", renders,
              "--out", str(out), "--device", "cpu"])
    return Report.load(out)


def test_multi_pair(setup):
    t = setup
    for d in ("mp/renders/a", "mp/renders/b", "mp/driver/a", "mp/driver/b", "mp/source"):
        (t / d).mkdir(parents=True)
    for f in sorted((t / "driver").iterdir()):
        for pair in ("a", "b"):
            shutil.copy(f, t / "mp/driver" / pair / f.name)
        shutil.copy(t / "same" / f.name, t / "mp/renders/a" / f.name)   # pair a: the right person
        shutil.copy(t / "other" / f.name, t / "mp/renders/b" / f.name)  # pair b: someone else
    shutil.copy(Path(INSTA) / "00000.png", t / "mp/source/a.png")
    shutil.copy(Path(INSTA) / "00000.png", t / "mp/source/b.png")
    cli.main(["eval", "cross-reenact-v1", "--renders", str(t / "mp/renders"), "--driver", str(t / "mp/driver"),
              "--source", str(t / "mp/source"), "--method", "mp", "--out", str(t / "mp.json"), "--device", "cpu"])
    r = Report.load(t / "mp.json")
    assert len(r.sample_ids) == 6 and r.sample_ids[0].startswith("a/")
    csim = dict(zip(r.sample_ids, r.samples["csim"], strict=True))
    a = [v for k, v in csim.items() if k.startswith("a/")]
    b = [v for k, v in csim.items() if k.startswith("b/")]
    assert min(a) > 0.8 > max(b)


def test_cross_reenact(setup, capsys):
    good = run(setup, "same", setup / "same.json")
    assert good.summary["csim"].mean > 0.85 and good.summary["aed"].mean < 1e-6 and good.summary["apd"].mean < 1e-3
    assert good.aggregate["face_rate"] == 1 and set(good.aggregate) == {"face_rate", "fid", "kid", "cmmd"}
    assert set(good.provenance["weights"]) >= {"arcface-buffalo-l", "mediapipe-face-landmarker",
                                               "inception-fid", "clip-vit-l-14-336"}
    bad = run(setup, "other", setup / "other.json")
    assert bad.summary["csim"].mean < 0.3 < good.summary["csim"].mean
    assert bad.aggregate["cmmd"] > good.aggregate["cmmd"]
    capsys.readouterr()
    cli.main(["table", str(setup / "same.json"), str(setup / "other.json")])
    out = capsys.readouterr().out
    assert "fid ↓" in out and "**" in out
