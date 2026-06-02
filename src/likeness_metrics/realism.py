"""Realism: does a set of avatar outputs look like real data? For cross-reenactment and generative avatars,
where no paired ground truth exists. All three compare *sets*, not individual images:

- FID: Fréchet distance between Gaussian fits of FID-Inception features (Heusel et al. 2017).
- KID: unbiased MMD with a cubic polynomial kernel on the same features, averaged over random subsets
  (Bińkowski et al. 2018). Less biased than FID at the few hundred images avatar papers usually have.
- CMMD: MMD with a Gaussian kernel on CLIP ViT-L/14@336 embeddings (Jayasumana et al. 2024).
- E-FID: Fréchet distance between Deep3DFaceRecon expression coefficients (``expression_features``), as
  talking-head work (Hallo, EchoMimic, Loopy) reports it: are the output's expressions distributed like real ones?

One per image, no reference set needed:

- CPBD: cumulative probability of blur detection (Narvekar and Karam 2011), a no-reference sharpness score.

``features`` runs a judge over images; the distances take feature matrices ``(N, D)``.
Statistics are in float64 on the CPU. FID matches pytorch-fid given the same features; KID follows clean-fid /
StyleGAN2-ADA; CMMD follows the reference implementation's kernel (sigma 10, scale 1000).
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn.functional as F

from ._tensor import astensor, float_dtype


def _feats(x) -> torch.Tensor:
    f = astensor(x, device="cpu", dtype=torch.float64).detach()
    if f.ndim != 2:
        raise ValueError(f"features must be (N, D), got {tuple(f.shape)}")
    return f


def frechet_distance(a, b, *, unbiased: bool = True) -> torch.Tensor:
    """``|mu_a - mu_b|^2 + Tr(S_a + S_b - 2 (S_a S_b)^(1/2))`` of two feature sets ``(N, D)``.

    The matrix square root is taken as ``(S_a^(1/2) S_b S_a^(1/2))^(1/2)``, symmetric, so its trace comes from
    eigenvalues without the complex round-off ``scipy.linalg.sqrtm`` needs to clean up. ``unbiased`` picks the
    covariance normaliser: N - 1 as pytorch-fid (default), or N as StyleGAN's FID and FVD code.
    """
    a, b = _feats(a), _feats(b)
    if min(len(a), len(b)) < 2:
        raise ValueError("the Fréchet distance needs at least 2 samples in each set")
    mu_a, mu_b = a.mean(0), b.mean(0)
    s_a, s_b = torch.cov(a.T, correction=int(unbiased)), torch.cov(b.T, correction=int(unbiased))
    w, v = torch.linalg.eigh(s_a)
    root_a = (v * w.clamp(min=0).sqrt()) @ v.T
    inner = torch.linalg.eigvalsh(root_a @ s_b @ root_a).clamp(min=0).sqrt().sum()
    return (mu_a - mu_b).pow(2).sum() + s_a.trace() + s_b.trace() - 2 * inner


def kernel_inception_distance(a, b, *, subsets: int = 100, subset_size: int = 1000, seed: int = 0) -> torch.Tensor:
    """KID: unbiased MMD^2, kernel ``(x . y / D + 1)^3``, mean over ``subsets`` random subsets of
    ``min(subset_size, N_a, N_b)`` images drawn without replacement from each set (clean-fid's procedure)."""
    a, b = _feats(a), _feats(b)
    d = a.shape[1]
    m = min(subset_size, a.shape[0], b.shape[0])
    if m < 2:
        raise ValueError("KID needs at least 2 samples in each set")
    g = torch.Generator().manual_seed(seed)
    total = torch.zeros((), dtype=torch.float64)
    for _ in range(subsets):
        x = b[torch.randperm(b.shape[0], generator=g)[:m]]
        y = a[torch.randperm(a.shape[0], generator=g)[:m]]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        off = (kxx.sum() - kxx.diagonal().sum()) + (kyy.sum() - kyy.diagonal().sum())
        total = total + off / (m - 1) - 2 * kxy.sum() / m
    return total / subsets / m


def cmmd(a, b, *, sigma: float = 10.0, scale: float = 1000.0) -> torch.Tensor:
    """CMMD: ``scale * MMD^2`` with a Gaussian kernel of width ``sigma`` on CLIP embeddings ``(N, D)``.

    As in the reference implementation the estimate includes the diagonal terms (it is not the unbiased form).
    """
    x, y = _feats(a), _feats(b)
    gamma = 1 / (2 * sigma**2)

    def k(p, q):
        sq = p.pow(2).sum(1)[:, None] + q.pow(2).sum(1)[None] - 2 * p @ q.T
        return torch.exp(-gamma * sq).mean()

    return scale * (k(x, x) + k(y, y) - 2 * k(x, y))


def features(images: Iterable, judge: str = "inception", *, device: str | torch.device = "cpu",
             batch_size: int = 32, resize: str = "pytorch-fid") -> torch.Tensor:
    """Judge features ``(N, D)`` of images (each ``(H, W, 3)`` in [0, 1], or a batch ``(N, H, W, 3)``).

    ``judge``: ``"inception"`` (2048-d, for FID and KID) or ``"clip"`` (768-d, unit length, for CMMD).
    ``resize`` (Inception only): ``"pytorch-fid"`` resizes to 299 bilinearly as pytorch-fid does;
    ``"antialias"`` uses an antialiased bicubic resize in the spirit of clean-fid (close to, not identical to,
    clean-fid's PIL resize). State which one you used.
    """
    if judge not in ("inception", "clip"):
        raise ValueError(f"judge must be 'inception' or 'clip', not {judge!r}")
    if resize not in ("pytorch-fid", "antialias"):
        raise ValueError(f"resize must be 'pytorch-fid' or 'antialias', not {resize!r}")
    dev = torch.device(device)
    if judge == "inception":
        from .judges.inception import load  # noqa: PLC0415
    else:
        from .judges.clip import load, preprocess  # noqa: PLC0415
    model = load(dev, float_dtype(dev))
    dtype = float_dtype(dev)

    def prepare(im) -> torch.Tensor:  # one image -> network input (3, S, S); images may differ in size
        x = astensor(im, device=dev, dtype=dtype)
        if x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"expected (H, W, 3) images, got {tuple(x.shape)}")
        if judge == "clip":
            return preprocess(x[None])[0]
        x = x.permute(2, 0, 1)[None]
        if resize == "pytorch-fid":
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        else:
            x = F.interpolate(x, size=(299, 299), mode="bicubic", align_corners=False, antialias=True)
        return 2 * x[0] - 1

    def run(batch: list[torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            e = model(torch.stack(batch))
        if judge == "clip":
            e = e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
        return e.cpu().double()

    if isinstance(images, torch.Tensor) and images.ndim in (3, 4):
        images = list(images) if images.ndim == 4 else [images]
    out, batch = [], []
    for im in images:
        batch.append(prepare(im))
        if len(batch) == batch_size:
            out.append(run(batch))
            batch = []
    if batch:
        out.append(run(batch))
    if not out:
        raise ValueError("no images")
    return torch.cat(out)



def expression_features(images, keypoints_5=None, tracker=None) -> torch.Tensor:
    """Deep3DFaceRecon expression coefficients ``(N, 64)`` (judge weights ``deep3dface``), for E-FID:
    ``frechet_distance(expression_features(outputs), expression_features(real))``. Arguments as
    ``identity.coefficients_3dmm``."""
    from .identity import coefficients_3dmm  # noqa: PLC0415
    from .judges.deep3dface import COEFFS  # noqa: PLC0415

    return coefficients_3dmm(images, keypoints_5, tracker)[:, COEFFS["expression"]].cpu().double()


#: CPBD constants (Narvekar and Karam 2011): edge-block threshold, fitting exponent, block size, and the just
#: noticeable blur width for low (<= 50) and high block contrast.
CPBD_THRESHOLD, CPBD_BETA, CPBD_BLOCK, CPBD_JNB = 0.002, 3.6, 64, (5.0, 3.0)


def _side_width(image, rows, cols, step: int, rising: bool):
    """Pixels from an edge to the extremum on one side (``step`` -1 left, +1 right), at most 101, as the
    reference's search: it stops where the intensity stops changing in the edge's direction."""
    import numpy as np  # noqa: PLC0415

    w = image.shape[1]
    done = np.zeros(len(rows), dtype=bool)
    out = np.full(len(rows), 101)
    for m in range(101):
        i_in, i_out = cols + step * (1 + m), cols + step * (2 + m)
        outside = (i_out < 0) | (i_out >= w)
        d = image[rows, np.clip(i_out, 0, w - 1)] - image[rows, np.clip(i_in, 0, w - 1)]
        stop = d >= 0 if rising == (step < 0) else d <= 0
        hit = ~done & (outside | stop)
        out[hit], done = m + 1, done | hit
    return out


def _edge_widths(sobel_edges, image):
    """Marziliano edge widths along the row at vertical edges (the reference's quirks kept)."""
    import numpy as np  # noqa: PLC0415

    gy, gx = np.gradient(image)
    vertical = np.where(gy == np.pi / 2, 90.0, 0.0)  # the reference's test; only exact pi / 2 counts
    angle = np.where(gx != 0, np.arctan2(gy, gx) * (180 / np.pi), vertical)
    widths = np.zeros(image.shape)
    if not np.any(angle):
        return widths
    q = 45 * np.round(angle / 45)
    h, w = image.shape
    inner = np.zeros_like(sobel_edges, dtype=bool)
    inner[1:-1, 1:-1] = sobel_edges[1:-1, 1:-1]
    for rising, sel in ((False, inner & ((q == 180) | (q == -180))), (True, inner & (q == 0))):
        rows, cols = np.nonzero(sel)
        if not len(rows):
            continue

        widths[rows, cols] = _side_width(image, rows, cols, -1, rising) + _side_width(image, rows, cols, 1, rising)
    return widths


def cpbd(images) -> torch.Tensor:
    """CPBD sharpness (higher is sharper, in [0, 1]) per image ``(..., H, W, 3)`` RGB or ``(..., H, W)`` grey,
    in [0, 1]; equals the ``cpbd`` package (python-cpbd, a port of the authors' MATLAB code) on the same grey
    image. RGB is turned into 8-bit grey (ITU-R 601 weights, rounded) as reading an image as greyscale does.
    Only whole 64 x 64 blocks count, so crop to the face first. Needs ``likeness-metrics[sharpness]``
    (scikit-image, for the Canny edges the reference uses)."""
    import numpy as np  # noqa: PLC0415
    from scipy.ndimage import convolve  # noqa: PLC0415
    from skimage.feature import canny  # noqa: PLC0415

    x = astensor(images)
    if x.shape[-1] == 3 and x.ndim >= 3:
        x = x @ torch.tensor([0.299, 0.587, 0.114], dtype=x.dtype, device=x.device)
    lead, (h, w) = x.shape[:-2], x.shape[-2:]
    grey = (x * 255).round().clamp(0, 255).reshape(-1, h, w).cpu().double().numpy()
    sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64).T / 8  # skimage HSOBEL, normalised
    out = []
    for im in grey:
        strength = convolve(im, sobel) ** 2
        strength[strength <= 2 * np.sqrt(np.mean(strength))] = 0
        z_c, z_r = np.zeros((h, 1)), np.zeros((1, w))
        thin = ((strength > np.c_[z_c, strength[:, :-1]]) & (strength > np.c_[strength[:, 1:], z_c])) | (
            (strength > np.r_[z_r, strength[:-1]]) & (strength > np.r_[strength[1:], z_r]))
        widths, edges = _edge_widths(thin, im), canny(im)
        hist, total = np.zeros(101), 0
        b = CPBD_BLOCK
        for i in range(h // b):
            for j in range(w // b):
                blk = (slice(b * i, b * (i + 1)), slice(b * j, b * (j + 1)))
                if np.count_nonzero(edges[blk]) <= b * b * CPBD_THRESHOLD:
                    continue
                bw = widths[blk][widths[blk] != 0]
                jnb = CPBD_JNB[0] if int(im[blk].max() - im[blk].min()) <= 50 else CPBD_JNB[1]
                p = 1 - np.exp(-np.abs(bw / jnb) ** CPBD_BETA)
                np.add.at(hist, np.round(p * 100).astype(int), 1)
                total += len(bw)
        out.append(hist[:64].sum() / total if total else 0.0)
    return torch.tensor(out, dtype=torch.float64).reshape(lead)
