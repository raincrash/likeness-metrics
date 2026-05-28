import numpy as np
import pytest

from likeness_metrics import Protocol, Report, appearance, cli, compare, table


class Toy(Protocol):
    name, version = "toy", 1
    metrics = {"psnr": "higher", "l1": "lower"}
    defaults = {"data_range": 1.0}

    def score(self, s):
        return {"psnr": appearance.psnr(s["pred"], s["gt"], data_range=self.params["data_range"]),
                "l1": float(np.abs(s["pred"] - s["gt"]).mean())}


def samples(noise, n=20, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(n):
        gt = rng.random((8, 8, 3))
        yield f"s{i}", {"gt": gt, "pred": np.clip(gt + rng.normal(0, noise, gt.shape), 0, 1)}


def test_hash_tracks_params():
    assert Toy().hash == Toy(data_range=1.0).hash != Toy(data_range=255.0).hash
    assert Toy().id == "toy-v1"
    with pytest.raises(TypeError):
        Toy(sigma=2)


def test_evaluate_roundtrip_table_compare(tmp_path, capsys):
    good, bad = Toy().evaluate(samples(0.02), "good"), Toy().evaluate(samples(0.1), "bad")
    good.save(tmp_path / "good.json")
    bad.save(tmp_path / "bad.json")
    loaded = Report.load(tmp_path / "good.json")
    assert loaded.summary == good.summary and loaded.sample_ids == good.sample_ids

    md = table([good, bad])
    assert "psnr ↑" in md and "l1 ↓" in md and md.count("**") == 4  # good is best on both
    assert r"\textbf" in table([good, bad], fmt="latex")
    assert compare(good, bad, "psnr").delta > 0

    with pytest.raises(ValueError, match="different protocols"):
        table([good, Toy(data_range=2.0).evaluate(samples(0.1), "x")])

    cli.main(["compare", str(tmp_path / "good.json"), str(tmp_path / "bad.json")])
    assert "(good better)" in capsys.readouterr().out
