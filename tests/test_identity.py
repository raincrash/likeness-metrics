import numpy as np
import pytest
import torch

from likeness_metrics import identity


def test_identity_metrics():
    e = torch.nn.functional.normalize(torch.randn(4, 16, dtype=torch.float64), dim=-1)
    assert identity.csim(e[0], e[0]).item() == pytest.approx(1)
    d = identity.drift(e)
    assert d.shape == (4,) and d[0].item() == pytest.approx(1)
    sims = e @ e.T
    assert identity.cross_view(e).item() == pytest.approx(((sims.sum() - 4) / 12).item())
    with pytest.raises(ValueError):
        identity.cross_view(e[:1])


def test_deep3dface_network_is_torchvision_resnet50_with_heads():
    tv = pytest.importorskip("torchvision")
    from likeness_metrics.judges.deep3dface import ReconNet
    torch.manual_seed(0)
    ours = ReconNet().double().eval()
    for m in ours.modules():  # non-trivial batch-norm statistics
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.uniform_(-0.1, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    ref = tv.models.resnet50().double().eval()
    ref.fc = torch.nn.Identity()
    ref.load_state_dict({k[9:]: v for k, v in ours.state_dict().items() if k.startswith("backbone.")})
    x = torch.rand(2, 3, 224, 224, dtype=torch.float64)
    with torch.no_grad():
        f = ref(x)[:, :, None, None]
        want = torch.cat([layer(f) for layer in ours.final_layers], 1).flatten(1)
        torch.testing.assert_close(ours(x), want, atol=1e-10, rtol=0)


def _reference_repo(monkeypatch):
    """The reference code, from a clone of sicxu/Deep3DFaceRecon_pytorch (it predates NumPy 2)."""
    import os
    from pathlib import Path
    repo = Path(os.environ.get("LIKENESS_METRICS_DEEP3DFACE_REPO", "/nonexistent"))
    if not repo.exists():
        pytest.skip("set LIKENESS_METRICS_DEEP3DFACE_REPO to a clone of sicxu/Deep3DFaceRecon_pytorch")
    for m in ("scipy", "skimage", "cv2"):
        pytest.importorskip(m)
    monkeypatch.setattr(np, "VisibleDeprecationWarning", np.exceptions.VisibleDeprecationWarning, raising=False)
    monkeypatch.syspath_prepend(str(repo))
    return repo


def test_deep3dface_mean_face_matches_the_reference_file(monkeypatch):
    repo = _reference_repo(monkeypatch)
    from util.load_mats import load_lm3d

    from likeness_metrics.judges.deep3dface import LM3D
    np.testing.assert_allclose(LM3D.numpy(), load_lm3d(str(repo / "BFM")), atol=1e-7)  # stored as float32


def test_deep3dface_alignment_and_coefficients_match_the_reference(monkeypatch):
    """Against ``util.preprocess.align_img`` from the reference repo, on a real frame, with its weights."""
    from pathlib import Path

    from conftest import INSTA, needs_weights
    from PIL import Image
    _reference_repo(monkeypatch)
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    needs_weights("deep3dface", "mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    import util.preprocess as ref
    pos = ref.POS  # its t is (2, 1); NumPy 2 refuses float() of a 1-element array, so hand back scalars
    monkeypatch.setattr(ref, "POS", lambda xp, x: (lambda t, s: (t.reshape(2), np.float64(s.item())))(*pos(xp, x)))
    align_img = ref.align_img

    from likeness_metrics._io import read_rgb
    from likeness_metrics.judges import deep3dface
    im = read_rgb(Path(INSTA) / "00100.png")[..., :3]
    kp = identity.keypoints_3dmm([im])[0]
    pil = Image.fromarray((im.numpy() * 255).round().astype(np.uint8))
    lm = kp.numpy().astype(np.float32).copy()
    lm[:, 1] = pil.size[1] - 1 - lm[:, 1]  # the reference's input convention (test.py's read_data)
    _, ref_crop, _, _ = align_img(pil, lm, deep3dface.LM3D.numpy())
    ref_crop = torch.from_numpy(np.asarray(ref_crop) / 255.0)
    ours = deep3dface.align(im.double(), kp.double())
    assert ours.shape == ref_crop.shape == (224, 224, 3)
    assert (ours - ref_crop).abs().mean().item() < 0.002  # bicubic filters differ (PIL a=-0.5, torch a=-0.75)
    net = deep3dface.load(torch.device("cpu"), torch.float64)
    with torch.no_grad():
        a = net(ours[None].permute(0, 3, 1, 2))[0]
        b = net(ref_crop[None].permute(0, 3, 1, 2))[0]
    assert identity.cosine(a[:80], b[:80]).item() > 0.9999
    assert identity.cosine(a[80:144], b[80:144]).item() > 0.999  # expression, for E-FID
