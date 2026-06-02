"""Region masks from 2D landmarks, for per-region scores: face, mouth, mouth interior, eyes.

Avatars fail in specific places (the mouth interior and teeth, the eyes), so protocols report each region as
well as the whole face. Masks here come from landmark polygons, so they depend only on where the face is, not on
the method being scored: every method is measured on the same pixels. Hair and neck need a parsing model and
are passed in as masks of their own.

Polygons are in the landmark order of MediaPipe Face Landmarker (478 points, from
``FaceLandmarksConnections``) and the 68-point Multi-PIE / 300W scheme.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._tensor import astensor

MEDIAPIPE = {
    "face": [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
             176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109],
    "mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
    "mouth_interior": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
    "left_eye": [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "right_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
}
_68 = {
    "face": list(range(0, 17)) + list(range(26, 16, -1)),
    "mouth": list(range(48, 60)),
    "mouth_interior": list(range(60, 68)),
    "left_eye": list(range(42, 48)),
    "right_eye": list(range(36, 42)),
}
SCHEMES = {"mediapipe": MEDIAPIPE, "68": _68}
REGIONS = ("face", "mouth", "mouth_interior", "eyes")
#: Outer eye corners (image-left first) per scheme: the face scale ``mouth_box`` is sized by.
OUTER_EYE_CORNERS = {"mediapipe": (33, 263), "68": (36, 45)}
#: Side of the oral box, in outer-eye-corner distances. The mouth's width is about 0.6 of it, so the box holds
#: the lips with a margin even wide open, and doesn't change size as the mouth moves.
MOUTH_BOX_SCALE = 1.0


def polygon_mask(polygon, height: int, width: int) -> torch.Tensor:
    """Pixels whose centres lie inside ``polygon`` ``(..., P, 2)`` (x, y in pixels), even-odd rule.

    Returns ``(..., H, W)`` bool.
    """
    poly = astensor(polygon)
    lead = poly.shape[:-2]
    poly = poly.reshape(-1, *poly.shape[-2:])
    ys = torch.arange(height, device=poly.device, dtype=poly.dtype) + 0.5
    xs = torch.arange(width, device=poly.device, dtype=poly.dtype) + 0.5
    out = []
    for p in poly:  # one polygon at a time bounds memory to H * W * P
        x0, y0 = p[:, 0], p[:, 1]
        x1, y1 = p.roll(-1, 0)[:, 0], p.roll(-1, 0)[:, 1]
        straddles = (y0[:, None] > ys[None]) != (y1[:, None] > ys[None])  # (P, H)
        t = (ys[None] - y0[:, None]) / torch.where(y1 == y0, torch.ones_like(y1), y1 - y0)[:, None]
        x_cross = x0[:, None] + t * (x1 - x0)[:, None]  # (P, H)
        crossings = straddles[:, :, None] & (xs[None, None] < x_cross[:, :, None])  # (P, H, W)
        out.append(crossings.sum(dim=0) % 2 == 1)
    return torch.stack(out).reshape(*lead, height, width)


def grow(mask, pixels: int) -> torch.Tensor:
    """Dilate (``pixels`` > 0) or erode (< 0) a bool mask ``(..., H, W)`` with a square of side ``2|pixels|+1``."""
    m = astensor(mask, dtype=torch.bool)
    if pixels == 0:
        return m
    lead, (h, w) = m.shape[:-2], m.shape[-2:]
    x = m.reshape(-1, 1, h, w).float()
    k = 2 * abs(pixels) + 1
    if pixels > 0:
        x = F.max_pool2d(x, k, stride=1, padding=abs(pixels))
    else:
        x = 1 - F.max_pool2d(1 - x, k, stride=1, padding=abs(pixels))
    return (x > 0.5).reshape(*lead, h, w)


def from_landmarks(landmarks, height: int, width: int, scheme: str = "mediapipe",
                   regions: tuple[str, ...] = REGIONS, pixels: int = 0) -> dict[str, torch.Tensor]:
    """Named bool masks ``(..., H, W)`` from 2D landmarks ``(..., K, >=2)`` in pixel coordinates.

    ``regions`` from ``face``, ``mouth`` (lips and interior), ``mouth_interior``, ``eyes`` (both),
    ``left_eye``, ``right_eye``. ``pixels`` grows (or, negative, shrinks) every mask, e.g. ``-3`` to keep
    scores off the silhouette edge. Landmarks must be in pixels (the MediaPipe judge's are); raw MediaPipe
    output is normalised to [0, 1] and is rejected here.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(SCHEMES)}, not {scheme!r}")
    idx = SCHEMES[scheme]
    pts = astensor(landmarks)[..., :2]
    need = max(max(v) for v in idx.values()) + 1
    if pts.shape[-2] < need:
        raise ValueError(f"{pts.shape[-2]} landmarks, but the {scheme!r} scheme needs {need}; pass scheme=")
    if max(height, width) > 8 and pts.abs().max() <= 1.5:
        raise ValueError("landmarks look normalised to [0, 1]; pass them in pixels (multiply by width and height)")

    def poly(name: str) -> torch.Tensor:
        return polygon_mask(pts[..., idx[name], :], height, width)

    out = {}
    for r in regions:
        if r == "eyes":
            m = poly("left_eye") | poly("right_eye")
        elif r in idx:
            m = poly(r)
        else:
            raise ValueError(f"unknown region {r!r}; known: eyes, {', '.join(idx)}")
        out[r] = grow(m, pixels)
    return out


def mouth_box(landmarks, scheme: str = "mediapipe", scale: float = MOUTH_BOX_SCALE) -> torch.Tensor:
    """The oral box: a square ``(..., 4)`` as ``x0, y0, x1, y1`` in pixels, from 2D landmarks ``(..., K, >=2)``.

    Centred on the mean of the outer lip contour (``mouth`` polygon), with side ``scale`` times the distance
    between the outer eye corners: it follows the face's size, not the mouth's shape, so an open and a closed
    mouth get the same box. Axis-aligned, so roll tilts the mouth inside it. Use the ground truth's (or the
    driver's) landmarks, and the same box for every method.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(SCHEMES)}, not {scheme!r}")
    pts = astensor(landmarks)[..., :2]
    left, right = OUTER_EYE_CORNERS[scheme]
    side = scale * torch.linalg.vector_norm(pts[..., right, :] - pts[..., left, :], dim=-1)
    centre = pts[..., SCHEMES[scheme]["mouth"], :].mean(dim=-2)
    half = (side / 2)[..., None]
    return torch.cat([centre - half, centre + half], dim=-1)


def crop(images, boxes, size: int) -> torch.Tensor:
    """Resample axis-aligned ``boxes`` ``(N, 4)`` (``x0, y0, x1, y1`` pixel edges) of images ``(N, H, W, C)``
    to ``(N, size, size, C)``: bilinear, zeros outside the image, differentiable. A box smaller than the output
    is upsampled; one much larger is not low-passed first, so keep boxes within a few times ``size``."""
    x = astensor(images)
    b = astensor(boxes, device=x.device, dtype=x.dtype).reshape(-1, 4)
    n, h, w, _ = x.shape
    if b.shape[0] != n:
        raise ValueError(f"{n} images but {b.shape[0]} boxes")
    t = (torch.arange(size, device=x.device, dtype=x.dtype) + 0.5) / size  # output pixel centres in [0, 1]
    px = b[:, None, 0] + t[None] * (b[:, None, 2] - b[:, None, 0])  # (N, size) image x of each output column
    py = b[:, None, 1] + t[None] * (b[:, None, 3] - b[:, None, 1])
    gx, gy = 2 * px / w - 1, 2 * py / h - 1  # pixel edges -> grid_sample coordinates (align_corners=False)
    grid = torch.stack([gx[:, None, :].expand(n, size, size), gy[:, :, None].expand(n, size, size)], dim=-1)
    out = F.grid_sample(x.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.permute(0, 2, 3, 1)
