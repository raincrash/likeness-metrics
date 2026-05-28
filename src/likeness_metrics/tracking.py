"""Capture and tracking accuracy: landmark error, normalised, and its cumulative distribution.

Landmarks are ``(..., K, D)`` with D = 2 or 3. Leading dimensions are samples; results are tensors.

The normaliser is always explicit, because it is the main reason NME numbers disagree between papers:
pass ``"bbox"`` or per-sample distances from ``interocular`` (or your own).
"""

from __future__ import annotations

import torch

from ._tensor import astensor, pair, values
from .regions import MEDIAPIPE

# Outer eye corners in the 68-point (Multi-PIE / 300W) scheme; inter-ocular NME in 300W uses these.
OUTER_EYE_CORNERS_68 = (36, 45)

#: Landmark index sets per facial region, for per-region NME.
REGIONS_68 = {"jaw": list(range(0, 17)), "brows": list(range(17, 27)), "nose": list(range(27, 36)),
              "eyes": list(range(36, 48)), "mouth": list(range(48, 68))}
#: MediaPipe Face Landmarker regions, from its connection sets (FACE_OVAL, eyes, eyebrows, lips).
REGIONS_MEDIAPIPE = {
    "oval": MEDIAPIPE["face"],
    "brows": [46, 53, 52, 65, 55, 70, 63, 105, 66, 107, 276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
    "eyes": MEDIAPIPE["right_eye"] + MEDIAPIPE["left_eye"],
    "mouth": MEDIAPIPE["mouth"] + MEDIAPIPE["mouth_interior"],
}

def interocular(gt, left: int = OUTER_EYE_CORNERS_68[0], right: int = OUTER_EYE_CORNERS_68[1]) -> torch.Tensor:
    """Distance between two ground-truth landmarks per sample (outer eye corners of the 68-point scheme)."""
    g = astensor(gt)
    return torch.linalg.vector_norm(g[..., left, :] - g[..., right, :], dim=-1)


def bbox_size(gt) -> torch.Tensor:
    """``sqrt(width * height)`` of the ground-truth landmarks' 2D bounding box, per sample."""
    g = astensor(gt)[..., :2]
    extent = g.amax(dim=-2) - g.amin(dim=-2)
    return torch.sqrt(extent[..., 0] * extent[..., 1])


def nme(pred, gt, norm) -> torch.Tensor:
    """Mean point-to-point error over the K landmarks, divided by ``norm``.

    ``norm``: ``"bbox"`` for ``bbox_size(gt)``, or per-sample distances broadcastable to the leading
    dimensions, such as ``interocular(gt)``. Multiply by 100 for the percentages most papers print.
    """
    p, g = pair(pred, gt)
    if isinstance(norm, str):
        if norm != "bbox":
            raise ValueError(f"unknown norm {norm!r}: use 'bbox' or distances")
        norm = bbox_size(g)
    d = astensor(norm, device=p.device, dtype=p.dtype)
    return torch.linalg.vector_norm(p - g, dim=-1).mean(dim=-1) / d


def auc(errors, threshold: float, steps: int = 10_000) -> torch.Tensor:
    """Area under the cumulative error distribution from 0 to ``threshold``, divided by ``threshold`` (0..1).

    For NME errors, ``auc(e, 0.08)`` and ``auc(e, 0.10)`` are the usual 300W / WFLW numbers.
    """
    e = _errors(errors).sort().values
    t = torch.linspace(0.0, threshold, steps + 1, dtype=e.dtype)
    ced = torch.searchsorted(e, t, right=True).to(e.dtype) / e.numel()
    return torch.trapezoid(ced, t) / threshold


def failure_rate(errors, threshold: float) -> torch.Tensor:
    """Share of samples whose error is above ``threshold``."""
    return (_errors(errors) > threshold).double().mean()


def _errors(errors) -> torch.Tensor:
    e = values(errors)
    if not torch.isfinite(e).all():  # a failed detection must not count as a perfect one
        raise ValueError(f"{int((~torch.isfinite(e)).sum())} errors are NaN or infinite; score failed "
                         "detections explicitly (e.g. as a large error) or leave them out")
    return e


def nme_by_region(pred, gt, norm, regions: dict[str, list[int]] = REGIONS_68) -> dict[str, torch.Tensor]:
    """``nme`` restricted to each region's landmarks (the normaliser stays the whole face's), e.g. to see that
    a tracker is good on the jaw and poor on the mouth. ``regions``: ``REGIONS_68``, ``REGIONS_MEDIAPIPE`` or
    your own name -> indices."""
    p, g = pair(pred, gt)
    if isinstance(norm, str):
        if norm != "bbox":
            raise ValueError(f"unknown norm {norm!r}: use 'bbox' or distances")
        norm = bbox_size(g)  # of the whole face, not of each region
    return {name: nme(p[..., idx, :], g[..., idx, :], norm) for name, idx in regions.items()}


def project(points, intrinsics, world_to_camera=None) -> torch.Tensor:
    """Pinhole projection of 3D points ``(..., K, 3)`` to pixels ``(..., K, 2)``; ``world_to_camera``
    ``(..., 4, 4)`` first if given. Camera looks down +z, pixel centres at integer + 0.5 (OpenCV)."""
    x = astensor(points)
    k = astensor(intrinsics, device=x.device, dtype=x.dtype)
    if world_to_camera is not None:
        m = astensor(world_to_camera, device=x.device, dtype=x.dtype)
        x = x @ m[..., :3, :3].mT + m[..., None, :3, 3]
    uvw = x @ k.mT
    return uvw[..., :2] / uvw[..., 2:3]


def reprojection_error(points, landmarks_2d, intrinsics, world_to_camera=None) -> torch.Tensor:
    """Mean pixel distance between projected 3D points (a tracked mesh's landmark vertices) and detected 2D
    landmarks, per frame. A self-consistency check of tracking and cameras, not accuracy against ground
    truth: it is only as good as the 2D detector."""
    uv = project(points, intrinsics, world_to_camera)
    return torch.linalg.vector_norm(uv - astensor(landmarks_2d, device=uv.device, dtype=uv.dtype), dim=-1).mean(-1)
