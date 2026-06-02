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


def _face_68(scale=1.0, shift=(0.0, 0.0)):
    lm = np.zeros((68, 2))
    lm[36], lm[45] = [30, 40], [70, 40]  # outer eye corners: 40 px apart
    lm[48:60] = np.stack([50 + 12 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False)),
                          75 + 5 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False))], 1)
    return lm * scale + shift


def test_mouth_box_follows_face_size_not_mouth_shape():
    box = regions.mouth_box(_face_68(), scheme="68")
    np.testing.assert_allclose(box.numpy(), [30, 55, 70, 95], atol=1e-12)
    np.testing.assert_allclose(regions.mouth_box(_face_68(2.0, (5, -3)), scheme="68").numpy(),
                               [65, 107, 145, 187], atol=1e-12)
    wide = _face_68()
    wide[48:60, 1] = 75 + (wide[48:60, 1] - 75) * 3  # mouth opens; centre and eyes unchanged
    np.testing.assert_allclose(regions.mouth_box(wide, scheme="68").numpy(), box.numpy(), atol=1e-12)
    assert regions.mouth_box(np.stack([_face_68()] * 3), scheme="68").shape == (3, 4)


def test_crop_is_exact_on_pixel_aligned_boxes(device):
    from conftest import tol
    img = torch.rand(2, 40, 50, 3, dtype=torch.float64).to(device, torch.float32 if device.type == "mps" else None)
    out = regions.crop(img, torch.tensor([[10, 5, 26, 21], [0, 0, 16, 16]], dtype=torch.float64), 16)
    torch.testing.assert_close(out[0], img[0, 5:21, 10:26], atol=tol(device), rtol=0)
    torch.testing.assert_close(out[1], img[1, :16, :16], atol=tol(device), rtol=0)
    half = regions.crop(img, torch.tensor([[10, 5, 26, 21]] * 2, dtype=torch.float64), 8)  # 2x2 averages
    want = img[0, 5:21, 10:26].reshape(8, 2, 8, 2, 3).mean(dim=(1, 3))
    torch.testing.assert_close(half[0], want, atol=tol(device), rtol=0)
