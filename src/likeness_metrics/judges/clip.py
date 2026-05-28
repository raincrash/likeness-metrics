"""CLIP ViT-L/14 at 336 px (OpenAI), image encoder only, rebuilt in PyTorch from OpenAI's checkpoint.

The checkpoint is a TorchScript archive fixed to fp16 on CUDA, so only its weights are used: the network is
OpenAI's VisionTransformer (pre-norm residual blocks, QuickGELU), here on any device and dtype.
Weights: ``likeness-metrics weights fetch clip-vit-l-14-336``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from . import cached_judge

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


class _MLP(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.c_fc, self.c_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        x = self.c_fc(x)
        return self.c_proj(x * torch.sigmoid(1.702 * x))  # QuickGELU


class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads)
        self.ln_1, self.ln_2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mlp = _MLP(d)

    def forward(self, x):  # (L, N, D)
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class _Transformer(nn.Module):
    def __init__(self, d: int, layers: int, heads: int):
        super().__init__()
        self.resblocks = nn.Sequential(*(_Block(d, heads) for _ in range(layers)))

    def forward(self, x):
        return self.resblocks(x)


class VisionTransformer(nn.Module):
    """``forward(x)``: NCHW normalised with ``MEAN``/``STD`` at ``resolution`` -> ``(N, 768)`` embeddings."""

    def __init__(self, resolution: int = 336, patch: int = 14, width: int = 1024, layers: int = 24,
                 heads: int = 16, out: int = 768):
        super().__init__()
        self.resolution = resolution
        self.conv1 = nn.Conv2d(3, width, patch, stride=patch, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros((resolution // patch) ** 2 + 1, width))
        self.ln_pre, self.ln_post = nn.LayerNorm(width), nn.LayerNorm(width)
        self.transformer = _Transformer(width, layers, heads)
        self.proj = nn.Parameter(torch.zeros(width, out))

    def forward(self, x):
        x = self.conv1(x).flatten(2).transpose(1, 2)  # (N, grid*grid, width)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = self.ln_pre(torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype))
        x = self.transformer(x.transpose(0, 1)).transpose(0, 1)
        return self.ln_post(x[:, 0]) @ self.proj


def preprocess(images: torch.Tensor, resolution: int = 336) -> torch.Tensor:
    """``(N, H, W, 3)`` in [0, 1] -> normalised NCHW at ``resolution``, as CMMD's reference does: centre crop to
    the largest square, then an antialiased bicubic resize (the reference uses PIL's; torch's antialiased
    bicubic is designed to match it closely, not bit for bit)."""
    x = images.permute(0, 3, 1, 2)
    h, w = x.shape[-2:]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    x = x[..., top:top + side, left:left + side]
    if side != resolution:
        x = F.interpolate(x, size=(resolution, resolution), mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


@cached_judge("clip-vit-l-14-336")
def load(device: torch.device, dtype: torch.dtype) -> VisionTransformer:
    archive = torch.jit.load(str(weights.path("clip-vit-l-14-336")), map_location="cpu")
    sd = {k[len("visual."):]: v.float() for k, v in archive.state_dict().items() if k.startswith("visual.")}
    m = VisionTransformer()
    m.load_state_dict(sd)
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False)
