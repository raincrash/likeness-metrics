"""Speech metrics. The SyncNet end-to-end checks need syncnet_python's demo clip (example.avi from
robots.ox.ac.uk/~vgg/software/lipsync/data/) as ``frames/*.jpg`` and ``audio.wav``, extracted as its demo does
(ffmpeg, 25 fps, 16 kHz mono), in ~/.cache/likeness-metrics/testdata/syncnet-demo or
$LIKENESS_METRICS_SYNC_DEMO."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import INSTA, needs_weights

from likeness_metrics import Report, cli, speech
from likeness_metrics._io import list_images, read_rgb

DEMO = Path(os.environ.get("LIKENESS_METRICS_SYNC_DEMO",
                           Path.home() / ".cache" / "likeness-metrics" / "testdata" / "syncnet-demo"))
rng = np.random.default_rng(0)


def test_mfcc_matches_python_speech_features():
    psf = pytest.importorskip("python_speech_features")
    from likeness_metrics.judges.syncnet import mfcc
    sig = rng.normal(0, 3000, 16000).astype(np.int16)
    sig[:500] = 0
    np.testing.assert_allclose(mfcc(torch.from_numpy(sig.astype(np.float64))).numpy(), psf.mfcc(sig, 16000),
                               atol=1e-11)


def test_syncnet_weights_load_exactly():
    needs_weights("syncnet-v2")
    from likeness_metrics import weights
    from likeness_metrics.judges import syncnet
    sd = torch.load(weights.path("syncnet-v2"), map_location="cpu", weights_only=True)
    ours = {k for k in syncnet.S().state_dict() if not k.endswith("num_batches_tracked")}  # newer than the file
    assert ours == set(sd)


@pytest.mark.skipif(not (DEMO / "audio.wav").exists(), reason="SyncNet demo clip not provided")
def test_sync_reproduces_syncnet_demo():
    needs_weights("syncnet-v2")
    frames = torch.stack([read_rgb(p) for p in list_images(DEMO / "frames")])
    audio, rate = speech.read_wav(DEMO / "audio.wav")
    s = speech.sync(frames, audio, rate, vshift=15)
    # syncnet_python's README: AV offset 3, min dist 5.353, confidence 10.021
    assert s.offset == 3 and s.distance == pytest.approx(5.353, abs=0.005)
    assert s.confidence == pytest.approx(10.02, abs=0.1)
    late = torch.cat([torch.zeros(640 * 4, dtype=audio.dtype), audio])[: len(audio)]
    assert speech.sync(frames, late, rate).offset == 3 - 4


def _codetalker_lve(pred, gt, lips):
    d = ((gt[:, lips] - pred[:, lips]) ** 2).sum(-1)  # (T, L)
    return d.max(1).mean()


def _codetalker_fdd(pred, gt, template, upper):
    def dyn(v):
        return (((v - template)[:, upper]) ** 2).sum(-1).std(0).mean()
    return dyn(gt) - dyn(pred)


def test_lve_fdd_match_codetalker_formulas():
    gt = rng.normal(size=(30, 50, 3))
    pred = gt + rng.normal(0, 0.1, gt.shape)
    tmpl = gt[0]
    lips, upper = np.arange(10, 20), np.arange(30, 45)
    want_lve, want_fdd = _codetalker_lve(pred, gt, lips), _codetalker_fdd(pred, gt, tmpl, upper)
    assert speech.lip_vertex_error(pred, gt, lips).item() == pytest.approx(want_lve, abs=1e-12)
    assert speech.fdd(pred, gt, tmpl, upper).item() == pytest.approx(want_fdd, abs=1e-12)
    assert speech.lip_vertex_error(gt, gt, lips).item() == 0


def test_speech_3d_protocol(tmp_path):
    (tmp_path / "pred").mkdir()
    (tmp_path / "gt").mkdir()
    for i in range(3):
        g = rng.normal(size=(20, 40, 3))
        np.save(tmp_path / "gt" / f"s{i}.npy", g)
        np.save(tmp_path / "pred" / f"s{i}.npy", g + rng.normal(0, 0.05 * (i + 1), g.shape))
    np.savetxt(tmp_path / "lips.txt", np.arange(5, 15), fmt="%d")
    np.save(tmp_path / "upper.npy", np.arange(20, 35))
    cli.main(["eval", "speech-3d", "--pred", str(tmp_path / "pred"), "--gt", str(tmp_path / "gt"),
              "--lip-vertices", str(tmp_path / "lips.txt"), "--upper-vertices", str(tmp_path / "upper.npy"),
              "--method", "m", "--out", str(tmp_path / "r.json")])
    r = Report.load(tmp_path / "r.json")
    lve = r.samples["lve"]
    assert len(lve) == 3 and lve[0] < lve[1] < lve[2]
    assert r.aggregate["lve_frames"] == pytest.approx(sum(lve) / 3)  # equal lengths: both weightings agree


def test_crop_faces():
    needs_weights("mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    frames = torch.stack([read_rgb(Path(INSTA) / f"{i:05d}.png") for i in (0, 1, 2)])
    crops = speech.crop_faces(frames)
    assert crops.shape == (3, 224, 224, 3)


@pytest.mark.skipif(not (DEMO / "audio.wav").exists(), reason="SyncNet demo clip not provided")
def test_talking_video_protocol(tmp_path):
    needs_weights("syncnet-v2", "raft-large", "i3d-fvd", "mediapipe-face-landmarker", "vgg16", "lpips-vgg")
    pytest.importorskip("torchvision")
    pytest.importorskip("mediapipe")
    for d in ("renders/demo", "gt/demo", "audio"):
        (tmp_path / d).mkdir(parents=True)
    for f in list_images(DEMO / "frames")[:100]:
        shutil.copy(f, tmp_path / "renders/demo" / f.name)
        shutil.copy(f, tmp_path / "gt/demo" / f.name)
    shutil.copy(DEMO / "audio.wav", tmp_path / "audio/demo.wav")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cli.main(["eval", "talking-video", "--renders", str(tmp_path / "renders"), "--audio", str(tmp_path / "audio"),
              "--gt", str(tmp_path / "gt"), "--method", "demo", "--out", str(tmp_path / "r.json"),
              "--set", "crop=none", 'lpips_net="vgg"', "--device", device])
    r = Report.load(tmp_path / "r.json")
    assert r.samples["av_offset"][0] == 3 and r.samples["lmd"][0] == pytest.approx(0, abs=1e-9)
    assert r.samples["tlp"][0] == pytest.approx(0, abs=1e-6) and r.aggregate["fvd"] == pytest.approx(0, abs=1e-2)
