"""DISTS (Ding et al. 2020, ``dingkeyan93/DISTS``): structure and texture similarity of VGG16 features.

The network is torchvision's ImageNet VGG16 with its max-pools replaced by L2 pooling (a 3 x 3 Hanning window,
stride 2), read after each stage, plus the image itself. For each of the 1475 channels it compares the two
images' global means (structure of texture) and their covariance (structure), weighted by learned ``alpha`` and
``beta``; the distance is 1 minus the weighted sum. Layer names follow the reference; weights: torchvision's
``vgg16`` plus the authors' ``alpha``/``beta`` (MIT).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from . import cached_judge

CHANNELS = [3, 64, 128, 256, 512, 512]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _L2Pool(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        a = torch.tensor([0.5, 1.0, 0.5], dtype=torch.float64)  # np.hanning(5)[1:-1]
        g = a[:, None] * a[None, :]
        self.register_buffer("filter", (g / g.sum())[None, None].repeat(channels, 1, 1, 1).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (F.conv2d(x**2, self.filter, stride=2, padding=1, groups=x.shape[1]) + 1e-12).sqrt()


class DISTS(nn.Module):
    """``forward(a, b)``: images ``(N, 3, H, W)`` in [0, 1] -> distances ``(N,)``."""

    def __init__(self):
        super().__init__()
        vgg = [nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), None,
               nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), None]
        for cin, cout in ((128, 256), (256, 512), (512, 512)):
            vgg += [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(),
                    nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(), None]
        pools = {4: 64, 9: 128, 16: 256, 23: 512}
        bounds = [(0, 4), (4, 9), (9, 16), (16, 23), (23, 30)]
        for s, (lo, hi) in enumerate(bounds, 1):
            stage = nn.Sequential()
            for i in range(lo, hi):
                stage.add_module(str(i), _L2Pool(pools[i]) if i in pools else vgg[i])
            setattr(self, f"stage{s}", stage)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, -1, 1, 1))
        self.alpha = nn.Parameter(torch.zeros(1, sum(CHANNELS), 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, sum(CHANNELS), 1, 1))

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, out = (x - self.mean) / self.std, [x]
        for s in range(1, 6):
            h = getattr(self, f"stage{s}")(h)
            out.append(h)
        return out

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        fa, fb = self._features(a), self._features(b)
        total = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha / total, CHANNELS, dim=1)
        beta = torch.split(self.beta / total, CHANNELS, dim=1)
        d1 = d2 = 0
        for k in range(len(CHANNELS)):
            ma, mb = fa[k].mean((2, 3), keepdim=True), fb[k].mean((2, 3), keepdim=True)
            d1 = d1 + (alpha[k] * (2 * ma * mb + 1e-6) / (ma**2 + mb**2 + 1e-6)).sum(1, keepdim=True)
            va, vb = ((fa[k] - ma) ** 2).mean((2, 3), keepdim=True), ((fb[k] - mb) ** 2).mean((2, 3), keepdim=True)
            cov = (fa[k] * fb[k]).mean((2, 3), keepdim=True) - ma * mb
            d2 = d2 + (beta[k] * (2 * cov + 1e-6) / (va + vb + 1e-6)).sum(1, keepdim=True)
        return 1 - (d1 + d2).flatten()

    def load(self, vgg16: dict, alpha_beta: dict) -> DISTS:
        """Load torchvision's VGG16 state dict (``features.*``) and the authors' ``alpha``/``beta``."""
        own = {}
        for s in range(1, 6):
            for name, _ in getattr(self, f"stage{s}").named_parameters():
                own[f"stage{s}.{name}"] = vgg16[f"features.{name}"]
        self.load_state_dict(own | {"alpha": alpha_beta["alpha"], "beta": alpha_beta["beta"]}, strict=False)
        return self


@cached_judge(lambda *_: ["vgg16", "dists"])
def load(device: torch.device, dtype: torch.dtype) -> DISTS:
    net = DISTS().load(torch.load(weights.path("vgg16"), map_location="cpu", weights_only=True),
                       torch.load(weights.path("dists"), map_location="cpu", weights_only=True))
    return net.to(device=device, dtype=dtype).eval().requires_grad_(False)
