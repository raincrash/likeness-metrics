"""I3D (Kinetics-400) for FVD: the TorchScript network StyleGAN-V's FVD uses, run as shipped.

``forward(x, rescale=True, resize=True, return_features=True)`` with ``x`` ``(N, 3, T, H, W)`` on the 0..255
scale returns 400-d pre-softmax features. It is float32 TorchScript; inputs are cast to float32.
Weights: ``likeness-metrics weights fetch i3d-fvd``.
"""

from __future__ import annotations

import torch

from .. import weights
from . import cached_judge


@cached_judge("i3d-fvd")
def load(device: torch.device):
    return torch.jit.load(str(weights.path("i3d-fvd")), map_location=device).eval()
