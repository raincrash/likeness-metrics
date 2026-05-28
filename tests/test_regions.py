import numpy as np
import pytest
import torch

from likeness_metrics import regions


def test_polygon_mask_square_and_triangle():
    sq = regions.polygon_mask([[2, 2], [6, 2], [6, 6], [2, 6]], 10, 10)
    want = np.zeros((10, 10), bool)
    want[2:6, 2:6] = True
    np.testing.assert_array_equal(sq.numpy(), want)
    tri = regions.polygon_mask([[0, 0], [100, 0], [0, 100]], 100, 100)
    assert tri.sum().item() == pytest.approx(5000, rel=0.02)  # half the square
    batch = regions.polygon_mask(torch.tensor([[[2, 2], [6, 2], [6, 6], [2, 6]]] * 3), 10, 10)
    assert batch.shape == (3, 10, 10) and (batch == sq).all()


def test_grow_and_shrink():
    m = torch.zeros(9, 9, dtype=torch.bool)
    m[3:6, 3:6] = True
    assert regions.grow(m, 1).sum().item() == 25
    assert regions.grow(m, -1).sum().item() == 1


def test_from_landmarks_68():
    rng = np.random.default_rng(0)
    lm = rng.uniform(20, 80, size=(68, 2))
    lm[0:17] = np.stack([np.linspace(10, 90, 17), 90 - 10 * np.sin(np.linspace(0, np.pi, 17))], 1)  # jaw
    lm[17:27] = np.stack([np.linspace(15, 85, 10), np.full(10, 10.0)], 1)  # brows across the top
    lm[48:60] = 50 + 8 * np.stack([np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False)),
                                    0.5 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False))], 1)
    lm[60:68] = 50 + 4 * np.stack([np.cos(np.linspace(0, 2 * np.pi, 8, endpoint=False)),
                                   0.3 * np.sin(np.linspace(0, 2 * np.pi, 8, endpoint=False))], 1)
    r = regions.from_landmarks(lm, 100, 100, scheme="68", regions=("face", "mouth", "mouth_interior"))
    assert r["face"][50, 50] and not r["face"][2, 2]
    assert (r["mouth_interior"] <= r["mouth"]).all() and r["mouth"].sum() < r["face"].sum()
    with pytest.raises(ValueError):
        regions.from_landmarks(lm, 100, 100, scheme="68", regions=("hair",))


def test_mediapipe_indices_in_range():
    for poly in regions.SCHEMES["mediapipe"].values():
        assert max(poly) < 478 and len(set(poly)) == len(poly)
