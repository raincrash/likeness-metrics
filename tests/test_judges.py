"""Judge networks against their reference implementations, on the fetched weights (skipped when absent)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import needs_weights

from likeness_metrics import weights


def test_arcface_matches_onnxruntime():
    needs_weights("arcface-buffalo-l")
    ort = pytest.importorskip("onnxruntime")
    from likeness_metrics.judges import arcface
    x = torch.rand(1, 3, 112, 112) * 2 - 1
    sess = ort.InferenceSession(str(weights.path("arcface-buffalo-l") / "w600k_r50.onnx"))
    want = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    got = arcface.load(torch.device("cpu"), torch.float64)(x.double()).numpy()
    np.testing.assert_allclose(got, want, atol=1e-5)


def test_alignment_matches_skimage_warp():
    pytest.importorskip("skimage")
    from skimage.transform import SimilarityTransform, warp

    from likeness_metrics.judges import arcface
    rng = np.random.default_rng(0)
    img = rng.random((200, 180, 3))
    kps = arcface.TEMPLATE.numpy() * 1.3 + [30, 40] + rng.normal(0, 1.5, (5, 2))
    tform = SimilarityTransform.from_estimate(kps, arcface.TEMPLATE.numpy())
    want = warp(img, tform.inverse, output_shape=(112, 112), order=1, mode="constant", cval=0)
    got = arcface.align(torch.from_numpy(img)[None], torch.from_numpy(kps)[None])[0].numpy()
    np.testing.assert_allclose(got[2:-2, 2:-2], want[2:-2, 2:-2], atol=1e-9)


def test_inception_matches_pytorch_fid(monkeypatch):
    needs_weights("inception-fid")
    pi = pytest.importorskip("pytorch_fid.inception")
    from likeness_metrics.judges import inception
    monkeypatch.setattr(pi, "load_state_dict_from_url",
                        lambda *a, **k: torch.load(weights.path("inception-fid"), map_location="cpu"))
    ref = pi.InceptionV3([3]).eval()
    x = torch.rand(2, 3, 299, 299)
    with torch.no_grad():
        want = ref(x)[0].flatten(1)
        got = inception.load(torch.device("cpu"), torch.float32)(2 * x - 1)
    assert torch.equal(got, want)


def test_clip_matches_open_clip():
    needs_weights("clip-vit-l-14-336")
    open_clip = pytest.importorskip("open_clip")
    from likeness_metrics.judges import clip
    archive = torch.jit.load(str(weights.path("clip-vit-l-14-336")), map_location="cpu")
    sd = {k[7:]: v.float() for k, v in archive.state_dict().items() if k.startswith("visual.")}
    ref = open_clip.create_model("ViT-L-14-336-quickgelu", pretrained=None).eval()
    ref.visual.load_state_dict(sd)
    x = torch.randn(1, 3, 336, 336)
    with torch.no_grad():
        np.testing.assert_allclose(clip.load(torch.device("cpu"), torch.float32)(x).numpy(),
                                   ref.visual(x).numpy(), atol=1e-5)


def test_mediapipe_reads_a_face():
    needs_weights("mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    from conftest import INSTA

    from likeness_metrics._io import read_rgb
    from likeness_metrics.judges.mediapipe import Tracker
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    with Tracker() as t:
        face = t(read_rgb(Path(INSTA) / "00000.png"))
        assert face is not None and face.landmarks.shape == (478, 3) and face.blendshapes.shape == (52,)
        assert face.landmarks[468, 0] < face.landmarks[473, 0]  # 468 is the image-left iris (ArcFace order)
        assert torch.linalg.det(face.rotation).item() == pytest.approx(1.0)
        assert t(np.zeros((128, 128, 3), np.uint8)) is None
