import numpy as np
import pytest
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
