"""Optical flow for temporal metrics: torchvision's RAFT (large, C+T+S+K+H weights).

Needs ``likeness-metrics[flow]`` (torchvision, for the RAFT architecture) and
``likeness-metrics weights fetch raft-large``. Frames are padded to a multiple of 8 for RAFT and the flow
cropped back; inputs are scaled to [-1, 1] as torchvision's preset does.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import weights
from . import cached_judge


@cached_judge("raft-large")
def load(device: torch.device):
    try:
        from torchvision.models.optical_flow import raft_large  # noqa: PLC0415
    except ImportError as e:
        raise ImportError("optical flow needs: pip install 'likeness-metrics[flow]'") from e
    m = raft_large(weights=None)
    m.load_state_dict(torch.load(weights.path("raft-large"), map_location="cpu", weights_only=True))
    return m.to(device).eval().requires_grad_(False)


def flow(a: torch.Tensor, b: torch.Tensor, *, iters: int = 12) -> torch.Tensor:
    """Flow ``(N, H, W, 2)`` from frames ``a`` to ``b`` ``(N, H, W, 3)`` in [0, 1]: pixel ``p`` of ``a`` is at
    ``p + flow[p]`` in ``b`` (x then y, pixels). Computed in float32."""
    model = load(a.device)
    h, w = a.shape[1:3]
    ph, pw = (-h) % 8, (-w) % 8
    if min(h + ph, w + pw) < 128:  # what RAFT sees after padding to a multiple of 8
        raise ValueError(f"RAFT optical flow needs frames of at least about 128 x 128 pixels, got {h} x {w}")

    def prep(x):
        x = x.permute(0, 3, 1, 2).float() * 2 - 1
        return F.pad(x, (0, pw, 0, ph), mode="replicate")

    with torch.no_grad():
        f = model(prep(a), prep(b), num_flow_updates=iters)[-1]
    return f[:, :, :h, :w].permute(0, 2, 3, 1)


def warp(x: torch.Tensor, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``x`` ``(N, H, W, C)`` at ``p + f[p]``: returns the warped image and a mask of samples that land
    inside the frame."""
    n, h, w = x.shape[:3]
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=f.dtype),
                            torch.arange(w, device=x.device, dtype=f.dtype), indexing="ij")
    px, py = xs + f[..., 0], ys + f[..., 1]
    grid = torch.stack([(2 * px + 1) / w - 1, (2 * py + 1) / h - 1], dim=-1)
    out = F.grid_sample(x.permute(0, 3, 1, 2).to(f.dtype), grid, mode="bilinear", padding_mode="border",
                        align_corners=False).permute(0, 2, 3, 1)
    inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    return out, inside
