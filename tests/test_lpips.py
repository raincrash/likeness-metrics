"""LPIPS parity with the reference ``lpips`` package. Offline: the random-backbone test needs no downloads, and
the pretrained test uses VGG16 only if it is already in the torch hub cache."""

from pathlib import Path

import lpips as ref_lpips
import numpy as np
import pytest
import torch

from likeness_metrics import appearance, weights
from likeness_metrics.judges import lpips as judge

LIN_DIR = Path(ref_lpips.__file__).parent / "weights" / "v0.1"
HUB_VGG = Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth"


def reference(net: str, pretrained_backbone: bool) -> ref_lpips.LPIPS:
    torch.manual_seed(0)
    return ref_lpips.LPIPS(net=net, pnet_rand=not pretrained_backbone, verbose=False).eval()


def ours_from(ref: ref_lpips.LPIPS, net: str) -> judge.LPIPS:
    backbone = {"features." + k.split(".", 1)[1]: v for k, v in ref.net.state_dict().items()}
    return judge.LPIPS(net).load(backbone, ref.state_dict()).eval()


def images(n=2, h=64, w=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.rand(n, 3, h, w, generator=g)
    return a, (a + 0.1 * torch.randn(n, 3, h, w, generator=g)).clamp(0, 1)


@pytest.mark.parametrize("net", ["alex", "vgg"])
def test_matches_package_with_same_weights(net):
    ref = reference(net, pretrained_backbone=False)
    ours = ours_from(ref, net)
    a, b = images()
    with torch.no_grad():
        want = ref(a, b, normalize=True).flatten()
        np.testing.assert_allclose(ours(2 * a - 1, 2 * b - 1).numpy(), want.numpy(), rtol=1e-5)
        want_map = ref.__class__(net=net, pnet_rand=True, spatial=True, verbose=False)
        want_map.load_state_dict(ref.state_dict())
        np.testing.assert_allclose(ours(2 * a - 1, 2 * b - 1, spatial=True).numpy(),
                                   want_map.eval()(a, b, normalize=True)[:, 0].numpy(), rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not HUB_VGG.exists(), reason="VGG16 not in the torch hub cache")
def test_pretrained_vgg_through_metric(tmp_path, monkeypatch):
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path))
    judge.load.cache_clear()
    weights.fetch("vgg16", accept_licence=True, source=HUB_VGG)
    weights.fetch("lpips-vgg", accept_licence=True, source=LIN_DIR / "vgg.pth")
    a, b = images(n=3)
    want = reference("vgg", pretrained_backbone=True)(a, b, normalize=True).flatten().detach()
    hwc = lambda x: x.permute(0, 2, 3, 1).double()  # noqa: E731
    got = appearance.lpips(hwc(a), hwc(b), net="vgg")
    assert got.shape == (3,) and got.dtype == torch.float64
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-4)

    mask = torch.zeros(64, 48, dtype=torch.bool)
    mask[10:40, 8:30] = True
    region = appearance.lpips(hwc(a), hwc(b), mask=mask, net="vgg")
    full_map = reference("vgg", True).__class__(net="vgg", spatial=True, verbose=False).eval()
    want_region = full_map(a, b, normalize=True)[:, 0][:, mask].mean(-1).detach()
    np.testing.assert_allclose(region.numpy(), want_region.numpy(), rtol=1e-4)

    x = hwc(a).requires_grad_()
    appearance.lpips(x, hwc(b), net="vgg").sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    judge.load.cache_clear()


def test_pretrained_alex_matches_package():
    from conftest import needs_weights
    needs_weights("alexnet", "lpips-alex")
    ref = reference("alex", pretrained_backbone=False)  # package's linear layers; backbone filled in below
    tv = torch.load(weights.path("alexnet"), map_location="cpu", weights_only=True)
    for name, t in ref.net.state_dict().items():  # net.sliceK.IDX.* <- torchvision features.IDX.*
        t.copy_(tv["features." + name.split(".", 1)[1]])
    judge.load.cache_clear()
    a, b = images(n=2)
    want = ref(a, b, normalize=True).flatten().detach()
    got = appearance.lpips(a.permute(0, 2, 3, 1).double(), b.permute(0, 2, 3, 1).double(), net="alex")
    np.testing.assert_allclose(got.numpy(), want.numpy(), rtol=1e-4)
    judge.load.cache_clear()


def test_missing_weights_say_how_to_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path))
    judge.load.cache_clear()
    with pytest.raises(FileNotFoundError, match="weights fetch alexnet"):
        appearance.lpips(np.zeros((64, 64, 3)), np.zeros((64, 64, 3)))
