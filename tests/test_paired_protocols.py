import json

import numpy as np
import pytest
from PIL import Image

from likeness_metrics import Report, cli, protocols


def face_landmarks(h, w, mouth_open):
    """68-point landmarks: an oval face, a mouth whose interior collapses when closed."""
    t = np.linspace(0, np.pi, 17)
    lm = np.zeros((68, 2))
    lm[0:17] = np.stack([w / 2 - 0.4 * w * np.cos(t), h / 2 + 0.4 * h * np.sin(t)], 1)
    lm[17:27] = np.stack([np.linspace(0.15 * w, 0.85 * w, 10), np.full(10, 0.25 * h)], 1)
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    lm[48:60] = np.stack([w / 2 + 0.15 * w * np.cos(a), 0.7 * h + 0.06 * h * np.sin(a)], 1)
    b = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    lm[60:68] = np.stack([w / 2 + 0.1 * w * np.cos(b), 0.7 * h + (0.04 * h if mouth_open else 0) * np.sin(b)], 1)
    e = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    for start, cx in ((36, 0.35), (42, 0.65)):
        lm[start:start + 6] = np.stack([cx * w + 0.1 * w * np.cos(e), 0.4 * h + 0.06 * h * np.sin(e)], 1)
    return lm


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    h, w = 64, 64
    subj, renders = tmp_path / "subject", tmp_path / "renders"
    (subj / "images").mkdir(parents=True)
    renders.mkdir()
    marks = {}
    for i in range(8):
        rgba = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        rgba[..., 3] = 255
        rgba[:4, :, 3] = 0  # transparent strip: composited over the background
        Image.fromarray(rgba).save(subj / "images" / f"{i:05d}.png")
        noisy = np.clip(rgba[..., :3].astype(int) + rng.integers(-8, 9, (h, w, 3)), 0, 255).astype(np.uint8)
        noisy[:4] = 0  # the render's background is black
        Image.fromarray(noisy).save(renders / f"{i:05d}.png")
        marks[f"{i:05d}.png"] = face_landmarks(h, w, mouth_open=i % 2 == 0).tolist()
    (tmp_path / "landmarks.json").write_text(json.dumps({"scheme": "68", "frames": marks}))
    return tmp_path


def test_insta_heldout_takes_the_last_frames(dataset, lpips_vgg):
    p = protocols.get("insta-heldout-v1")(test_frames=3)
    report = p.evaluate(p.samples(dataset / "renders", dataset / "subject"), "noisy")
    assert report.sample_ids == ["00005.png", "00006.png", "00007.png"]
    assert set(report.summary) == {"psnr", "ssim", "lpips"}
    assert 25 < report.summary["psnr"].mean < 40 and report.summary["lpips"].mean < 0.5


def test_regions_and_cli(dataset, lpips_vgg, capsys):
    out = dataset / "report.json"
    cli.main(["eval", "paired-images", "--renders", str(dataset / "renders"),
              "--gt", str(dataset / "subject/images"),
              "--landmarks", str(dataset / "landmarks.json"), "--method", "noisy", "--out", str(out),
              "--set", 'lpips_net="vgg"', "region_erode_px=1", "--device", "cpu"])
    r = Report.load(out)
    assert r.params["lpips_net"] == "vgg" and r.params["region_erode_px"] == 1 and r.provenance["device"] == "cpu"
    assert {"psnr/face", "lpips/mouth", "ssim/eyes", "psnr/mouth_interior"} <= set(r.summary)
    # closed mouths have no interior: those frames are skipped, not scored as 0 or inf
    assert r.summary["psnr/mouth_interior"].n == 4 and r.samples["psnr/mouth_interior"][1] is None
    assert r.summary["psnr/face"].n == 8
    assert set(r.provenance["weights"]) == {"vgg16", "lpips-vgg"}
    assert r.provenance["weights"]["vgg16"].startswith("397923af")
    assert "psnr/face" in capsys.readouterr().out


def test_control_metrics_on_real_frames(tmp_path, lpips_vgg):
    import shutil
    from pathlib import Path

    from conftest import INSTA
    pytest.importorskip("mediapipe")
    hub = Path.home() / ".cache" / "likeness-metrics" / "mediapipe-face-landmarker"
    if not Path(INSTA).exists() or not hub.exists():
        pytest.skip("INSTA frames or MediaPipe weights not on this machine")
    (tmp_path / "weights" / "mediapipe-face-landmarker").mkdir(parents=True, exist_ok=True)
    for f in hub.iterdir():  # the lpips_vgg fixture points the weights cache at tmp_path
        shutil.copy(f, tmp_path / "weights" / "mediapipe-face-landmarker" / f.name)
    gt, ren = tmp_path / "gt", tmp_path / "ren"
    gt.mkdir()
    ren.mkdir()
    for i, n in enumerate((1000, 1100)):
        shutil.copy(Path(INSTA) / f"{n:05d}.png", gt / f"{i}.png")
        shutil.copy(Path(INSTA) / f"{n + 40:05d}.png", ren / f"{i}.png")  # a different moment: motion error
    shutil.copy(gt / "0.png", ren / "0.png")  # frame 0 rendered perfectly
    p = protocols.get("paired-images")(control=True, lpips_net="vgg")
    r = p.evaluate(p.samples(ren, gt), "m")
    assert r.samples["akd"][0] == pytest.approx(0, abs=1e-6) and r.samples["akd"][1] > 1
    assert r.samples["aed"][0] == pytest.approx(0, abs=1e-6)


def test_missing_renders_are_an_error(dataset):
    (dataset / "renders" / "00003.png").unlink()
    p = protocols.get("paired-images")()
    with pytest.raises(FileNotFoundError, match="1 of 8 renders missing"):
        list(p.samples(dataset / "renders", dataset / "subject/images"))
    with pytest.raises(KeyError, match="known"):
        protocols.get("nope")
