"""Inputs to tensors: torch tensors stay where they are, anything array-like (numpy, MLX, JAX, lists) is
converted. Floating-point work is float64 by default, float32 on MPS (which has no float64)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def float_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


def astensor(x: Any, *, device: torch.device | str | None = None,
             dtype: torch.dtype | None = None) -> torch.Tensor:
    """``x`` as a tensor on ``device`` (default: its own, or the CPU). ``dtype`` defaults to ``float_dtype``.

    Conversion keeps autograd: a metric on tensors that require grad can be backpropagated through.
    """
    t = x if isinstance(x, torch.Tensor) else torch.from_numpy(np.array(x))
    device = torch.device(device) if device is not None else t.device
    return t.to(device=device, dtype=dtype or float_dtype(device))


def pair(pred: Any, gt: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """``pred`` and ``gt`` as same-shape float tensors on ``pred``'s device (or ``gt``'s if only it's a tensor)."""
    like = pred if isinstance(pred, torch.Tensor) else gt
    device = like.device if isinstance(like, torch.Tensor) else None
    p, g = astensor(pred, device=device), astensor(gt, device=device)
    if p.shape != g.shape:
        raise ValueError(f"pred and gt shapes differ: {tuple(p.shape)} vs {tuple(g.shape)}")
    return p, g


def values(x: Any) -> torch.Tensor:
    """Per-sample scores as a flat, detached float64 CPU tensor (for statistics). Moved to the CPU before the
    cast, since MPS has no float64."""
    t = x.detach().cpu() if isinstance(x, torch.Tensor) else x
    return astensor(t, device="cpu", dtype=torch.float64).flatten()


def indices(x: Any, device: torch.device | str | None = None) -> torch.Tensor:
    """Integer indices (faces, vertex ids) as a long tensor on ``device``, from tensors on any device or arrays."""
    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x))
    return t.to(device=device or t.device, dtype=torch.long)
