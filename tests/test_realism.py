from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import linalg

from likeness_metrics import realism

rng = np.random.default_rng(0)


def test_fid_matches_scipy():
    a, b = rng.normal(size=(300, 32)), rng.normal(0.2, 1.1, size=(250, 32))
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    want = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(s1 + s2) - 2 * np.trace(linalg.sqrtm(s1 @ s2).real)
    assert realism.frechet_distance(a, b).item() == pytest.approx(want, rel=1e-10)
    assert realism.frechet_distance(a, a).item() == pytest.approx(0, abs=1e-8)


def _kid_reference(a, b, m):
    """clean-fid's formula on one subset: the whole of both sets."""
    n = a.shape[1]
    x, y = b[:m], a[:m]
    kxx, kyy, kxy = (x @ x.T / n + 1) ** 3, (y @ y.T / n + 1) ** 3, (x @ y.T / n + 1) ** 3
    t = (kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (m - 1) - 2 * kxy.sum() / m
    return t / m


def test_kid_matches_formula_and_orders_correctly():
    a, b = rng.normal(size=(120, 16)), rng.normal(0.3, 1.0, size=(120, 16))
    # a single subset covering both sets is a permutation of them: the formula is permutation invariant
    got = realism.kernel_inception_distance(a, b, subsets=1, subset_size=120).item()
    assert got == pytest.approx(_kid_reference(a, b, 120), rel=1e-10)
    near = realism.kernel_inception_distance(a, rng.normal(size=(120, 16)), subsets=20, subset_size=60)
    assert near.item() < got


def test_cmmd():
    a, b = rng.normal(size=(50, 8)), rng.normal(size=(40, 8))
    gamma = 1 / 200

    def k(p, q):
        return np.exp(-gamma * ((p[:, None] - q[None]) ** 2).sum(-1)).mean()

    assert realism.cmmd(a, b).item() == pytest.approx(1000 * (k(a, a) + k(b, b) - 2 * k(a, b)), rel=1e-10)
    assert realism.cmmd(a, a).item() == pytest.approx(0, abs=1e-12)


def _cpbd_reference(monkeypatch):
    """python-cpbd; it imports ``scipy.ndimage.imread``, which SciPy removed (only its command line used it)."""
    import scipy.ndimage
    pytest.importorskip("skimage")
    monkeypatch.setattr(scipy.ndimage, "imread", None, raising=False)
    return pytest.importorskip("cpbd")


def test_cpbd_matches_python_cpbd(monkeypatch):
    cpbd = _cpbd_reference(monkeypatch)
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(192.0), torch.arange(256.0), indexing="ij")
    scene = 0.5 + 0.4 * torch.sign(torch.sin(xx / 9) * torch.cos(yy / 13))  # hard edges
    scores = []
    for blur in (0, 1, 3):
        k = torch.ones(1, 1, 1, 2 * blur + 1) / (2 * blur + 1)
        im = torch.nn.functional.conv2d(scene[None, None], k, padding=(0, blur))[0, 0]
        im = (im + 0.02 * torch.randn(im.shape, generator=g)).clamp(0, 1).double()
        want = cpbd.compute((im * 255).round().numpy())
        scores.append(realism.cpbd(im).item())
        assert scores[-1] == pytest.approx(want, abs=1e-12)
    assert scores[0] > scores[1] > scores[2]  # blur lowers it


def test_cpbd_on_real_frames(monkeypatch):
    cpbd = _cpbd_reference(monkeypatch)
    from conftest import INSTA

    from likeness_metrics._io import list_images, read_rgb
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    for p in list_images(INSTA)[:3]:
        x = read_rgb(p)
        grey = (x @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64) * 255).round().numpy()
        assert realism.cpbd(x).item() == pytest.approx(cpbd.compute(grey), abs=1e-12)


def test_efid_is_frechet_distance_of_expression_coefficients():
    from conftest import INSTA, needs_weights

    from likeness_metrics._io import list_images, read_rgb
    needs_weights("deep3dface", "mediapipe-face-landmarker")
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    frames = torch.stack([read_rgb(p) for p in list_images(INSTA)[:24:3]])
    e = realism.expression_features(frames)
    assert e.shape == (8, 64) and e.dtype == torch.float64
    from likeness_metrics import identity
    np.testing.assert_allclose(e.numpy(), identity.coefficients_3dmm(frames)[:, 80:144].numpy(), atol=1e-12)
    assert realism.frechet_distance(e, e).abs().item() < 1e-6
