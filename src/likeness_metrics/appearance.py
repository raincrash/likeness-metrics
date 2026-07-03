"""Appearance fidelity: the avatar's render against the real frame, optionally inside a mask (face, mouth).

Images are channels-last ``(..., H, W, C)`` with values in ``[0, data_range]``; masks are ``(..., H, W)`` bool.
Leading dimensions are samples: results are tensors with one value per sample, on the input's device.
Everything here is differentiable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._tensor import astensor, pair


def _mask(mask, like: torch.Tensor) -> torch.Tensor:
    m = astensor(mask, device=like.device, dtype=torch.bool).expand(like.shape[:-1])
    if not m.flatten(-2).any(-1).all():
        raise ValueError("a mask is empty")
    return m.to(like.dtype)


def _images(pred, gt) -> tuple[torch.Tensor, torch.Tensor]:
    p, g = pair(pred, gt)
    if p.ndim < 3:
        raise ValueError(f"images must be (..., H, W, C), got {tuple(p.shape)}")
    return p, g


#: Frames per forward pass or SSIM block: a whole clip in one batch runs out of memory on long videos.
_JUDGE_BATCH = 16
_SSIM_BATCH = 32


def psnr(pred, gt, mask=None, data_range: float = 1.0, max_db: float | None = None) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB, over all pixels or the masked ones (every channel of a masked pixel).

    Identical images give ``inf``, as in ``skimage.metrics.peak_signal_noise_ratio``, which this matches.
    ``max_db`` caps the value instead (protocols use 100 dB), so a mean over frames stays finite.
    """
    p, g = _images(pred, gt)
    db = 10 * torch.log10(data_range**2 / _masked_mean((p - g) ** 2, mask))
    return db if max_db is None else db.clamp(max=max_db)


def _gaussian_blur(x: torch.Tensor, sigma: float, truncate: float = 3.5) -> torch.Tensor:
    """Separable Gaussian blur of ``(N, 1, H, W)`` with scipy's kernel and ``reflect`` border."""
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    r = int(truncate * sigma + 0.5)
    if min(x.shape[-2:]) < r:
        raise ValueError(f"images must be at least {r} pixels on each side for sigma {sigma}")
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = torch.cat([x[..., :r, :].flip(-2), x, x[..., -r:, :].flip(-2)], dim=-2)
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    x = torch.cat([x[..., :r].flip(-1), x, x[..., -r:].flip(-1)], dim=-1)
    return F.conv2d(x, k.view(1, 1, 1, -1))


def _ssim_map_block(p: torch.Tensor, g: torch.Tensor, data_range: float, sigma: float) -> torch.Tensor:
    n, h, w, c = p.shape
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def planes(x: torch.Tensor) -> torch.Tensor:  # (N, H, W, C) -> (N * C, 1, H, W)
        return x.movedim(-1, -3).reshape(-1, 1, h, w)

    stats = _gaussian_blur(torch.cat([planes(x) for x in (p, g, p * p, g * g, p * g)]), sigma)
    mu_p, mu_g, pp, gg, pg = stats.chunk(5)
    var_p, var_g, cov = pp - mu_p**2, gg - mu_g**2, pg - mu_p * mu_g
    s = ((2 * mu_p * mu_g + c1) * (2 * cov + c2)) / ((mu_p**2 + mu_g**2 + c1) * (var_p + var_g + c2))
    return s.reshape(n, c, h, w).mean(dim=-3)


def ssim_map(pred, gt, data_range: float = 1.0, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM ``(..., H, W)``, averaged over channels.

    Wang et al. 2004: Gaussian window (sigma 1.5, truncated at 3.5 sigma, so 11 x 11), K1 0.01, K2 0.03,
    population covariance, reflected borders. Equals the ``full=True`` map of ``skimage.metrics.
    structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False)``, averaged over channels.
    """
    p, g = _images(pred, gt)
    *lead, h, w, c = p.shape
    fp, fg = p.reshape(-1, h, w, c), g.reshape(-1, h, w, c)
    s = torch.cat([_ssim_map_block(fp[i:i + _SSIM_BATCH], fg[i:i + _SSIM_BATCH], data_range, sigma)
                   for i in range(0, fp.shape[0], _SSIM_BATCH)])
    return s.reshape(*lead, h, w)


def ssim(pred, gt, mask=None, data_range: float = 1.0, sigma: float = 1.5) -> torch.Tensor:
    """Mean of ``ssim_map`` over all pixels or the masked ones.

    Without a mask this averages the whole map; scikit-image instead crops a border of ``(win - 1) / 2`` pixels
    before averaging, so the two differ slightly near the edges (the maps themselves are identical).
    """
    s = ssim_map(pred, gt, data_range, sigma)
    if mask is None:
        return s.mean(dim=(-2, -1))
    m = _mask(mask, s[..., None])
    return (s * m).sum(dim=(-2, -1)) / m.sum(dim=(-2, -1))



def _masked_mean(err: torch.Tensor, mask) -> torch.Tensor:
    """Mean of per-pixel, per-channel ``err`` ``(..., H, W, C)`` over all pixels or the masked ones."""
    if mask is None:
        return err.mean(dim=(-3, -2, -1))
    m = _mask(mask, err)
    return (err * m[..., None]).sum(dim=(-3, -2, -1)) / (m.sum(dim=(-2, -1)) * err.shape[-1])


def l1(pred, gt, mask=None) -> torch.Tensor:
    """Mean absolute error over all pixels or the masked ones."""
    p, g = _images(pred, gt)
    return _masked_mean((p - g).abs(), mask)


def mse(pred, gt, mask=None) -> torch.Tensor:
    """Mean squared error over all pixels or the masked ones."""
    p, g = _images(pred, gt)
    return _masked_mean((p - g) ** 2, mask)


def lpips(pred, gt, mask=None, net: str = "alex", data_range: float = 1.0) -> torch.Tensor:
    """LPIPS v0.1 distance (lower is better), ``net`` ``"alex"`` or ``"vgg"``. Needs fetched weights.

    Without a mask this is exactly ``lpips.LPIPS(net=net)(pred, gt, normalize=True)``. With a mask it is the mean
    of the package's spatial map (``spatial=True``) over the masked pixels: the region's perceptual error, with
    context from outside the mask still seen by the network. Papers that instead black out the background
    before scoring get different numbers; say which you use.
    """
    from .judges.lpips import load  # noqa: PLC0415 (loads weights; only when used)

    p, g = _images(pred, gt)
    *lead, h, w, c = p.shape
    if c != 3:
        raise ValueError(f"LPIPS needs RGB images, got {c} channels")
    smallest = {"alex": 31, "vgg": 16}.get(net, 0)
    if min(h, w) < smallest:
        raise ValueError(f"LPIPS ({net}) needs images of at least {smallest} x {smallest} pixels, got {h} x {w}")
    model = load(net, p.device, p.dtype)

    def nchw(x: torch.Tensor) -> torch.Tensor:
        return (x * (2 / data_range) - 1).reshape(-1, h, w, 3).permute(0, 3, 1, 2)

    a, b = nchw(p), nchw(g)
    if mask is None:
        out = torch.cat([model(a[i:i + _JUDGE_BATCH], b[i:i + _JUDGE_BATCH])
                         for i in range(0, a.shape[0], _JUDGE_BATCH)])
        return out.reshape(lead)
    m = _mask(mask, p)
    d = torch.cat([model(a[i:i + _JUDGE_BATCH], b[i:i + _JUDGE_BATCH], spatial=True)
                   for i in range(0, a.shape[0], _JUDGE_BATCH)]).reshape(*lead, h, w)
    return (d * m).sum(dim=(-2, -1)) / m.sum(dim=(-2, -1))


#: MS-SSIM's scale weights (Wang, Simoncelli and Bovik 2003), finest first.
MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def ms_ssim(pred, gt, data_range: float = 1.0) -> torch.Tensor:
    """Multi-scale SSIM (higher is better), as in Wang et al. 2003 and ``pytorch_msssim.ms_ssim``.

    Five scales: an 11-tap Gaussian window (sigma 1.5) applied without padding, contrast-structure terms at the
    four finer scales and the full SSIM at the coarsest, each clipped at 0, combined with ``MS_SSIM_WEIGHTS``;
    2 x 2 average pooling between scales. Computed per channel, then averaged. Images must be larger than 160
    pixels on each side.
    """
    p, g = _images(pred, gt)
    *lead, h, w, c = p.shape
    if min(h, w) <= 160:
        raise ValueError(f"MS-SSIM needs images larger than 160 pixels on each side, got {h} x {w}")
    fp, fg = p.reshape(-1, h, w, c), g.reshape(-1, h, w, c)
    out = torch.cat([_ms_ssim_block(fp[i:i + _SSIM_BATCH], fg[i:i + _SSIM_BATCH], data_range)
                     for i in range(0, fp.shape[0], _SSIM_BATCH)])
    return out.reshape(lead)


def _ms_ssim_block(p: torch.Tensor, g: torch.Tensor, data_range: float) -> torch.Tensor:
    n, h, w, c = p.shape
    x, y = (t.permute(0, 3, 1, 2).reshape(-1, 1, h, w) for t in (p, g))
    t = torch.arange(11, dtype=p.dtype, device=p.device) - 5
    k = torch.exp(-(t**2) / (2 * 1.5**2))
    k = k / k.sum()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2

    def blur(z: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.conv2d(z, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))

    terms = []
    for level in range(len(MS_SSIM_WEIGHTS)):
        mx, my = blur(x), blur(y)
        sx, sy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
        cs = (2 * sxy + c2) / (sx + sy + c2)
        if level < len(MS_SSIM_WEIGHTS) - 1:
            terms.append(cs.flatten(1).mean(-1).clamp_min(0))
            pad = [s % 2 for s in x.shape[-2:]]
            x, y = (F.avg_pool2d(z, 2, padding=pad) for z in (x, y))
        else:
            terms.append((((2 * mx * my + c1) / (mx**2 + my**2 + c1)) * cs).flatten(1).mean(-1).clamp_min(0))
    wts = torch.tensor(MS_SSIM_WEIGHTS, dtype=p.dtype, device=p.device)
    out = torch.prod(torch.stack(terms) ** wts[:, None], dim=0)  # (N * C,)
    return out.view(n, c).mean(-1)


def dists(pred, gt, data_range: float = 1.0) -> torch.Tensor:
    """DISTS distance (Ding et al. 2020; lower is better): structure and texture similarity of VGG16 features,
    so it tolerates texture resampling (hair, skin pores) that LPIPS and SSIM punish. Equals the authors'
    ``DISTS_pytorch.DISTS()(pred, gt)``. Needs the ``vgg16`` and ``dists`` weights."""
    from .judges.dists import load  # noqa: PLC0415

    p, g = _images(pred, gt)
    *lead, h, w, c = p.shape
    if c != 3:
        raise ValueError(f"DISTS needs RGB images, got {c} channels")
    model = load(p.device, p.dtype)
    nchw = lambda x: (x / data_range).reshape(-1, h, w, 3).permute(0, 3, 1, 2)  # noqa: E731
    a, b = nchw(p), nchw(g)
    out = torch.cat([model(a[i:i + _JUDGE_BATCH], b[i:i + _JUDGE_BATCH])
                     for i in range(0, a.shape[0], _JUDGE_BATCH)])
    return out.reshape(lead)


#: Resolution the oral box is resampled to before LPIPS, so the score doesn't depend on the video's resolution.
ORAL_SIZE = 128


def oral_lpips(pred, gt, landmarks, scheme: str = "mediapipe", net: str = "alex",
               size: int = ORAL_SIZE, data_range: float = 1.0) -> torch.Tensor:
    """LPIPS on the oral box (lower is better): how well the lips, teeth and tongue are rendered.

    ``landmarks`` ``(..., K, 2)`` (pixels, usually the ground truth's) give ``regions.mouth_box``: a square
    centred on the lips, one outer-eye-corner distance wide. Both images are resampled from that box to
    ``size`` x ``size`` (bilinear) and scored with LPIPS over the whole crop, nothing masked. Fixed geometry, so
    numbers compare across methods, resolutions and frames. Needs fetched LPIPS weights.
    """
    from .regions import crop, mouth_box  # noqa: PLC0415

    p, g = _images(pred, gt)
    *lead, h, w, c = p.shape
    boxes = mouth_box(astensor(landmarks, device=p.device, dtype=p.dtype), scheme)
    if boxes.shape[:-1] != tuple(lead):
        raise ValueError(f"landmarks give {tuple(boxes.shape[:-1])} boxes for {tuple(lead)} images")
    a = crop(p.reshape(-1, h, w, c), boxes.reshape(-1, 4), size)
    b = crop(g.reshape(-1, h, w, c), boxes.reshape(-1, 4), size)
    return lpips(a, b, net=net, data_range=data_range).reshape(lead)


def by_region(metric, pred, gt, regions: dict, **kwargs) -> dict[str, torch.Tensor]:
    """``metric(pred, gt, mask, **kwargs)`` once per named mask: ``{"face": ..., "mouth": ...}``.

    ``regions`` maps names to masks (``None`` for the full frame); see ``regions.from_landmarks``.
    """
    return {name: metric(pred, gt, mask, **kwargs) for name, mask in regions.items()}
