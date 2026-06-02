"""Temporal stability of tracked points (landmarks, vertices) over a sequence ``(..., T, K, D)``."""

from __future__ import annotations

import torch

from ._tensor import astensor, pair


def jitter(seq, fps: float | None = None) -> torch.Tensor:
    """Mean acceleration magnitude per sequence: each point's second difference, averaged over time and points.

    Smooth motion (constant velocity) scores 0; frame-to-frame shake scores high. In units per frame squared,
    or per second squared when ``fps`` is given. Needs at least 3 frames.
    """
    x = astensor(seq)
    if x.ndim < 3 or x.shape[-3] < 3:
        raise ValueError(f"need (..., T, K, D) with T >= 3, got {tuple(x.shape)}")
    acc = x[..., 2:, :, :] - 2 * x[..., 1:-1, :, :] + x[..., :-2, :, :]
    j = torch.linalg.vector_norm(acc, dim=-1).mean(dim=(-2, -1))
    return j * fps**2 if fps else j


def flicker(frames, reference=None, *, device: str | torch.device = "cpu", occlusion: bool = True,
            batch_size: int = 8) -> torch.Tensor:
    """Warping error (Lai et al. 2018): how much each frame differs from the previous one carried along the
    motion. Per transition, the masked mean over pixels of ``|O_t - warp(O_{t-1})|^2`` (summed over channels),
    averaged over transitions. Lower is steadier.

    ``frames``: ``(T, H, W, 3)`` in [0, 1]. The motion (RAFT flow from ``t`` to ``t-1``) comes from
    ``reference`` when given, typically the ground-truth video, otherwise from ``frames`` themselves.
    ``occlusion`` masks pixels failing the forward-backward flow check (Sundaram et al. 2010) and pixels
    whose match leaves the frame.
    """
    from .judges.flow import flow, warp  # noqa: PLC0415

    dev = torch.device(device)
    o = astensor(frames, device=dev, dtype=torch.float32)
    ref = o if reference is None else astensor(reference, device=dev, dtype=torch.float32)
    if o.shape != ref.shape or o.ndim != 4 or o.shape[0] < 2:
        raise ValueError("need frames (T >= 2, H, W, 3), and a reference of the same shape")
    errs = []
    for s in range(1, o.shape[0], batch_size):
        t = torch.arange(s, min(s + batch_size, o.shape[0]), device=dev)
        back = flow(ref[t], ref[t - 1])  # where each pixel of t is in t-1
        prev, mask = warp(o[t - 1], back)
        if occlusion:
            fwd, _ = warp(flow(ref[t - 1], ref[t]), back)  # forward flow, sampled at the matches
            lhs = (back + fwd).pow(2).sum(-1)
            mask = mask & (lhs <= 0.01 * (back.pow(2).sum(-1) + fwd.pow(2).sum(-1)) + 0.5)
        m = mask.to(o.dtype)
        e = (o[t] - prev).pow(2).sum(-1)
        n = m.sum(dim=(1, 2))
        errs.append(torch.where(n > 0, (e * m).sum(dim=(1, 2)) / n.clamp(min=1), torch.nan))
    errs = torch.cat(errs).cpu().double()
    valid = ~torch.isnan(errs)  # a transition with no trackable pixel says nothing about flicker
    if not valid.any():
        raise ValueError("no pixel could be followed between any two frames (all occluded or out of view)")
    return errs[valid].mean()


def tlp(pred, gt, *, net: str = "alex", batch_size: int = 16) -> torch.Tensor:
    """tLP (TecoGAN, Chu et al. 2020): mean over transitions of ``|LPIPS(p_t, p_{t-1}) - LPIPS(g_t, g_{t-1})|``,
    for videos ``(T, H, W, 3)``. Zero when the output changes between frames exactly as much, perceptually, as
    the ground truth does. (TecoGAN prints it x 100.) ``batch_size`` transitions go through LPIPS at a time."""
    from .appearance import lpips  # noqa: PLC0415

    p, g = pair(pred, gt)
    if p.shape[0] < 2:
        raise ValueError("need two videos of the same shape with at least 2 frames")
    d = []
    for s in range(1, p.shape[0], batch_size):
        e = min(s + batch_size, p.shape[0])
        d.append((lpips(p[s:e], p[s - 1:e - 1], net=net) - lpips(g[s:e], g[s - 1:e - 1], net=net)).abs())
    return torch.cat(d).mean()


def fvd_features(clips, *, device: str | torch.device = "cpu") -> torch.Tensor:
    """I3D features ``(N, 400)`` of video clips, each ``(T, H, W, 3)`` in [0, 1] (FVD uses 16 frames).

    Runs StyleGAN-V's TorchScript I3D the way its FVD does: frames quantised to 8 bits, the network's own
    rescale to [-1, 1] and bilinear resize to 224, pre-softmax logits as features. float32.
    """
    from .judges.i3d import load  # noqa: PLC0415

    dev = torch.device(device)
    model = load(dev)
    out = []
    with torch.no_grad():
        for clip in clips:
            x = astensor(clip, device=dev, dtype=torch.float32)
            if x.ndim != 4 or x.shape[0] < 9:  # the network's minimum; FVD's convention is 16 frames
                raise ValueError(f"I3D needs clips (T >= 9, H, W, 3); FVD uses 16 frames. Got {tuple(x.shape)}")
            x = torch.floor(x.clamp(0, 1) * 255 + 0.5)  # what StyleGAN-V's uint8 conversion does
            x = x.permute(3, 0, 1, 2)[None].contiguous()  # (1, 3, T, H, W); the network uses .view
            out.append(model(x, rescale=True, resize=True, return_features=True))
    if not out:
        raise ValueError("no clips")
    return torch.cat(out).cpu().double()


def fvd(a, b) -> torch.Tensor:
    """FVD between two sets of I3D features (``fvd_features``): the Fréchet distance with StyleGAN-V's biased
    (divide-by-N) covariance."""
    from .realism import frechet_distance  # noqa: PLC0415

    return frechet_distance(a, b, unbiased=False)
