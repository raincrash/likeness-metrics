import numpy as np
import pytest
import torch
from conftest import tol
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from likeness_metrics import appearance

rng = np.random.default_rng(0)


def pair(shape=(48, 40, 3)):
    gt = rng.random(shape)
    return np.clip(gt + rng.normal(0, 0.05, shape), 0, 1), gt


def on(device, *xs):
    return [torch.tensor(x, device=device) for x in xs] if device.type != "mps" else [
        torch.tensor(x, dtype=torch.float32, device=device) for x in xs]


def test_psnr_matches_skimage(device):
    pred, gt = pair()
    got = appearance.psnr(*on(device, pred, gt))
    assert got.device.type == device.type
    assert got.item() == pytest.approx(peak_signal_noise_ratio(gt, pred, data_range=1.0), abs=tol(device) * 100)


def test_psnr_mask_uses_only_masked_pixels():
    pred, gt = pair()
    mask = np.zeros(gt.shape[:2], bool)
    mask[10:30, 5:25] = True
    pred[~mask] = 0  # damage outside the mask: must not matter
    want = 10 * np.log10(1 / ((pred - gt)[mask] ** 2).mean())
    assert appearance.psnr(pred, gt, mask).item() == pytest.approx(want)


def test_psnr_batched_and_identical():
    pred, gt = pair((4, 16, 16, 3))
    batch = appearance.psnr(pred, gt)
    assert batch.shape == (4,)
    assert batch[2].item() == pytest.approx(appearance.psnr(pred[2], gt[2]).item())
    assert appearance.psnr(gt[0], gt[0]).item() == float("inf")


def test_ssim_map_matches_skimage(device):
    pred, gt = pair()
    _, full = structural_similarity(gt, pred, data_range=1.0, channel_axis=-1, gaussian_weights=True,
                                    sigma=1.5, use_sample_covariance=False, full=True)
    got = appearance.ssim_map(*on(device, pred, gt)).cpu().double().numpy()
    np.testing.assert_allclose(got, full.mean(-1), atol=tol(device) * 10)


def test_ssim_batched_identical_and_mask():
    pred, gt = pair((3, 24, 20, 3))
    assert appearance.ssim(pred, gt).shape == (3,)
    assert appearance.ssim(pred, gt)[1].item() == pytest.approx(appearance.ssim(pred[1], gt[1]).item())
    assert appearance.ssim(gt[0], gt[0]).item() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="empty"):
        appearance.ssim(gt[0], gt[0], np.zeros(gt.shape[1:3], bool))


def test_differentiable():
    pred, gt = pair()
    p = torch.tensor(pred, requires_grad=True)
    (appearance.psnr(p, gt) + appearance.ssim(p, gt)).backward()
    assert p.grad is not None and torch.isfinite(p.grad).all()


def test_bfloat16_and_numpy_inputs():
    pred, gt = pair()
    low = torch.tensor(pred, dtype=torch.bfloat16)
    assert appearance.psnr(low, gt).dtype == torch.float64
    assert appearance.psnr(low, gt).item() == pytest.approx(appearance.psnr(low.double().numpy(), gt).item())


def test_l1_mse_and_regions():
    pred, gt = pair()
    mask = np.zeros(gt.shape[:2], bool)
    mask[5:20, 5:20] = True
    assert appearance.l1(pred, gt).item() == pytest.approx(np.abs(pred - gt).mean())
    assert appearance.mse(pred, gt, mask).item() == pytest.approx(((pred - gt)[mask] ** 2).mean())
    out = appearance.by_region(appearance.psnr, pred, gt, {"full": None, "box": mask})
    assert out["full"].item() == pytest.approx(appearance.psnr(pred, gt).item())
    assert out["box"].item() == pytest.approx(appearance.psnr(pred, gt, mask).item())


def _pair(h=200, w=177, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand(2, 3, h, w, generator=g, dtype=torch.float64)
    return a, (a + 0.1 * torch.randn(a.shape, generator=g, dtype=torch.float64)).clamp(0, 1)


def test_ms_ssim_matches_pytorch_msssim():
    from pytorch_msssim import ms_ssim
    a, b = _pair()
    t = torch.arange(11, dtype=torch.float64) - 5
    win = torch.exp(-(t**2) / (2 * 1.5**2))
    win = (win / win.sum()).view(1, 1, -1).repeat(3, 1, 1)  # its own kernel, in float64
    want = ms_ssim(a, b, data_range=1.0, size_average=False, win=win[:, None])
    got = appearance.ms_ssim(a.permute(0, 2, 3, 1), b.permute(0, 2, 3, 1))
    np.testing.assert_allclose(got.numpy(), want.numpy(), atol=1e-12)
    assert appearance.ms_ssim(a.permute(0, 2, 3, 1), a.permute(0, 2, 3, 1)).tolist() == pytest.approx([1, 1])
    with pytest.raises(ValueError, match="160"):
        appearance.ms_ssim(torch.zeros(160, 300, 3), torch.zeros(160, 300, 3))


def test_dists_matches_the_authors_package(monkeypatch):
    """``DISTS_pytorch.DISTS`` with the same VGG16 and alpha/beta, both in float64."""
    from conftest import needs_weights
    needs_weights("vgg16", "dists")
    torchvision = pytest.importorskip("torchvision")
    import DISTS_pytorch.DISTS_pt as ref_mod

    from likeness_metrics import weights
    from likeness_metrics.judges import dists as judge
    vgg = torchvision.models.vgg16()
    vgg.load_state_dict(torch.load(weights.path("vgg16"), weights_only=True))
    monkeypatch.setattr(ref_mod.models, "vgg16", lambda **_: vgg)  # no download: the fetched file
    ref = ref_mod.DISTS(load_weights=False)
    ab = torch.load(weights.path("dists"), weights_only=True)
    ref.alpha.data, ref.beta.data = ab["alpha"], ab["beta"]
    ref = ref.double().eval()
    judge.load.cache_clear()
    a, b = _pair(96, 80)
    got = appearance.dists(a.permute(0, 2, 3, 1), b.permute(0, 2, 3, 1))
    np.testing.assert_allclose(got.numpy(), ref(a, b).detach().numpy(), atol=1e-12)
    assert appearance.dists(a.permute(0, 2, 3, 1), a.permute(0, 2, 3, 1)).abs().max() < 1e-12
    judge.load.cache_clear()


def test_ssim_scores_long_clips_in_blocks_identically():
    """Clips longer than the SSIM block size are scored in chunks; the values must not depend on it."""
    x = torch.tensor(rng.random((70, 24, 24, 3)))
    y = torch.tensor(np.clip(rng.random((70, 24, 24, 3)), 0, 1))
    whole = appearance.ssim(x, y)
    parts = torch.cat([appearance.ssim(x[:20], y[:20]), appearance.ssim(x[20:], y[20:])])
    assert whole.shape == (70,) and torch.allclose(whole, parts)
