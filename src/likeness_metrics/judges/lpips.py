"""LPIPS v0.1 (Zhang et al. 2018), reimplemented without torchvision or the ``lpips`` package.

Same computation as ``lpips.LPIPS(net=..., version="0.1")``: inputs scaled to [-1, 1], the ScalingLayer
shift and scale, five backbone stages, channel-normalised features, squared differences weighted by the learned
1x1 layers, averaged over space and summed over stages. ``spatial=True`` upsamples each stage's map to the input
size (bilinear) before summing, as the package does. Weights: the torchvision ImageNet backbone and the LPIPS
linear layers, both fetched (``likeness-metrics weights fetch alexnet lpips-alex``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from . import cached_judge

_SHIFT = (-0.030, -0.088, -0.188)
_SCALE = (0.458, 0.448, 0.450)
_VGG16 = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512]


def _alexnet() -> tuple[nn.Sequential, list[int], list[int]]:
    f = nn.Sequential(
        nn.Conv2d(3, 64, 11, stride=4, padding=2), nn.ReLU(),
        nn.MaxPool2d(3, 2), nn.Conv2d(64, 192, 5, padding=2), nn.ReLU(),
        nn.MaxPool2d(3, 2), nn.Conv2d(192, 384, 3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, 3, padding=1), nn.ReLU(),
        nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
    )
    return f, [2, 5, 8, 10, 12], [64, 192, 384, 256, 256]


def _vgg16() -> tuple[nn.Sequential, list[int], list[int]]:
    layers: list[nn.Module] = []
    c = 3
    for v in _VGG16:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
            c = v
    return nn.Sequential(*layers), [4, 9, 16, 23, 30], [64, 128, 256, 512, 512]


_NETS = {"alex": (_alexnet, "alexnet"), "vgg": (_vgg16, "vgg16")}


class LPIPS(nn.Module):
    """``forward(a, b)``: NCHW images in [-1, 1] -> ``(N,)`` distances, or ``(N, H, W)`` maps with ``spatial``."""

    def __init__(self, net: str = "alex"):
        super().__init__()
        if net not in _NETS:
            raise ValueError(f"net must be one of {sorted(_NETS)}, not {net!r}")
        self.features, self.ends, chans = _NETS[net][0]()
        self.lins = nn.ModuleList(nn.Conv2d(c, 1, 1, bias=False) for c in chans)
        self.register_buffer("shift", torch.tensor(_SHIFT).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor(_SCALE).view(1, 3, 1, 1))

    def load(self, backbone: dict, lins: dict) -> LPIPS:
        """Load a torchvision state dict (``features.*`` keys) and an LPIPS linear-layer state dict."""
        self.features.load_state_dict({k[len("features."):]: v for k, v in backbone.items()
                                       if k.startswith("features.") and int(k.split(".")[1]) < self.ends[-1]})
        self.lins.load_state_dict({f"{i}.weight": lins[f"lin{i}.model.1.weight"] for i in range(len(self.lins))})
        return self

    def _stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        out, start = [], 0
        for end in self.ends:
            for layer in self.features[start:end]:
                x = layer(x)
            out.append(x / (x.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10))
            start = end
        return out

    def forward(self, a: torch.Tensor, b: torch.Tensor, spatial: bool = False) -> torch.Tensor:
        fa, fb = self._stages((a - self.shift) / self.scale), self._stages((b - self.shift) / self.scale)
        total = 0
        for lin, x, y in zip(self.lins, fa, fb, strict=True):
            d = lin((x - y) ** 2)
            if spatial:
                total = total + F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)
            else:
                total = total + d.mean(dim=(2, 3), keepdim=True)
        return total[:, 0] if spatial else total.flatten()


@cached_judge(lambda net, *_: [_NETS[net][1], f"lpips-{net}"] if net in _NETS else [])
def load(net: str, device: torch.device, dtype: torch.dtype) -> LPIPS:
    m = LPIPS(net)
    m.load(
        torch.load(weights.path(_NETS[net][1]), map_location="cpu", weights_only=True),
        torch.load(weights.path(f"lpips-{net}"), map_location="cpu", weights_only=True),
    )
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False)
