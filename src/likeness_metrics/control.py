"""Control: does the avatar do what it is driven to do? The cross-reenactment table.

When motion comes from another person there is no ground-truth frame, so the avatar's output and the driving
frame are both read by the same judge tracker and its readings compared:

- AED, average expression distance: mean absolute difference of expression coefficients.
- APD, average pose distance: angle in degrees between the two head rotations.
- AKD, average keypoint distance: mean distance in pixels between corresponding landmarks.
- Landmark adherence: NME between the output's and the driver's MediaPipe landmarks after a similarity fit,
  normalised by the driver's outer-eye-corner distance (``landmark_adherence``), overall or per region.
- AGD, average gaze distance: distance between the two gaze directions MediaPipe's eye blendshapes imply
  (``gaze``). A proxy: blendshape scores, not angles, so it ranks methods but has no unit of degrees.

**Definitions vary between papers.** Avatar papers usually compute AED/APD on 3DMM coefficients from their
own face reconstruction network; FOMM's "AED" is an *identity* embedding distance (see ``identity``). Here the
judge is MediaPipe (blendshape scores and head pose), the definitions are the ones above, and the judge is
recorded in every report: compare numbers only within one judge and definition.

Pure functions take judge readings (tensors); ``read`` runs the MediaPipe judge on images.
"""

from __future__ import annotations

import torch

from ._tensor import astensor, pair


def expression_distance(a, b) -> torch.Tensor:
    """Mean absolute difference of expression coefficients ``(..., E)``: one value per sample (AED)."""
    p, g = pair(a, b)
    return (p - g).abs().mean(dim=-1)


def rotation_angle(a, b) -> torch.Tensor:
    """Geodesic angle in degrees between rotations ``(..., 3, 3)`` (APD)."""
    ra, rb = pair(a, b)
    rel = ra.mT @ rb
    cos = (rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    axis = torch.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                        rel[..., 1, 0] - rel[..., 0, 1]], dim=-1)
    sin = torch.linalg.vector_norm(axis, dim=-1) / 2
    return torch.rad2deg(torch.atan2(sin, cos))  # accurate at small angles, where acos is not


def keypoint_distance(a, b) -> torch.Tensor:
    """Mean Euclidean distance between corresponding keypoints ``(..., K, D)``, in their units (AKD)."""
    p, g = pair(a, b)
    return torch.linalg.vector_norm(p - g, dim=-1).mean(dim=-1)


def _fit(src: torch.Tensor, dst: torch.Tensor, align: str) -> torch.Tensor:
    from .geometry import umeyama  # noqa: PLC0415

    if align == "none":
        return src
    if align != "similarity":
        raise ValueError(f"align must be 'similarity' or 'none', not {align!r}")
    return umeyama(src, dst).apply(src)


def landmark_adherence(output, driver, *, output_neutral=None, driver_neutral=None, align: str = "similarity",
                       scheme: str = "mediapipe", regions: dict[str, list[int]] | None = None):
    """How closely the output's landmarks follow the driver's: NME ``(...)``, or a dict of NMEs per region.

    ``output``, ``driver``: 2D landmarks ``(..., K, 2)`` from the same judge (MediaPipe's 478, or ``scheme="68"``).
    With ``align="similarity"`` the output is first fitted onto the driver (least squares over all landmarks:
    scale, rotation, translation), so framing and head size don't count, only shape and expression; the error
    is the mean point distance divided by the driver's outer-eye-corner distance (multiply by 100 for %).

    Across identities the faces' own shapes differ, so even a perfect reenactment scores above 0. Passing each
    face's neutral frame (``output_neutral``, ``driver_neutral``, ``(K, 2)`` or one per sample) compares
    *displacements* from neutral instead: each face is fitted onto its own neutral frame and the motion
    vectors (in units of that face's eye-corner distance) are compared. ``regions``: name -> landmark indices,
    e.g. ``tracking.REGIONS_MEDIAPIPE``, for one score per region (the normaliser stays the whole face's).
    """
    from .regions import OUTER_EYE_CORNERS  # noqa: PLC0415

    o, d = pair(output, driver)
    o, d = o[..., :2], d[..., :2]
    left, right = OUTER_EYE_CORNERS[scheme]

    def eyes(x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(x[..., right, :] - x[..., left, :], dim=-1)

    if (output_neutral is None) != (driver_neutral is None):
        raise ValueError("pass both neutral frames or neither")
    if output_neutral is None:
        diff = (_fit(o, d, align) - d) / eyes(d)[..., None, None]
    else:
        on = astensor(output_neutral, device=o.device, dtype=o.dtype)[..., :2].expand_as(o)
        dn = astensor(driver_neutral, device=o.device, dtype=o.dtype)[..., :2].expand_as(d)
        motion_o = (_fit(o, on, align) - on) / eyes(on)[..., None, None]
        motion_d = (_fit(d, dn, align) - dn) / eyes(dn)[..., None, None]
        diff = motion_o - motion_d
    err = torch.linalg.vector_norm(diff, dim=-1)
    if regions is None:
        return err.mean(dim=-1)
    return {name: err[..., idx].mean(dim=-1) for name, idx in regions.items()}


def gaze(blendshapes) -> torch.Tensor:
    """Gaze direction ``(..., 2)`` from MediaPipe's eight ``eyeLook*`` blendshapes, both eyes averaged:
    ``x`` positive towards the person's left, ``y`` positive upwards, each in [-1, 1].

    Per eye, horizontal is (look towards the person's left) - (look towards their right): for the left eye
    ``eyeLookOutLeft - eyeLookInLeft``, for the right eye ``eyeLookInRight - eyeLookOutRight``; vertical is
    ``eyeLookUp - eyeLookDown``. A proxy for gaze, not an angle; use a gaze-estimation network for degrees.
    """
    from .judges.mediapipe import BLENDSHAPES  # noqa: PLC0415

    b = astensor(blendshapes)
    i = {n: BLENDSHAPES.index(n) for n in BLENDSHAPES}

    def s(name):
        return b[..., i[name]]

    x = ((s("eyeLookOutLeft") - s("eyeLookInLeft")) + (s("eyeLookInRight") - s("eyeLookOutRight"))) / 2
    y = ((s("eyeLookUpLeft") - s("eyeLookDownLeft")) + (s("eyeLookUpRight") - s("eyeLookDownRight"))) / 2
    return torch.stack([x, y], dim=-1)


def gaze_distance(a, b) -> torch.Tensor:
    """AGD: Euclidean distance between two ``gaze`` directions ``(..., 2)``: one value per sample."""
    p, g = pair(a, b)
    return torch.linalg.vector_norm(p - g, dim=-1)


def read(images, tracker=None) -> list:
    """MediaPipe readings (``judges.mediapipe.Face``, or ``None`` where no face is found) for each image."""
    from .judges.mediapipe import Tracker  # noqa: PLC0415

    own = tracker is None
    tracker = tracker or Tracker()
    try:
        return [tracker(im) for im in images]
    finally:
        if own:
            tracker.close()


def compare_faces(output, driver, landmarks: bool = True) -> dict[str, float]:
    """AED, APD, AGD and (optionally) AKD between two MediaPipe readings (``judges.mediapipe.Face``)."""
    from .judges.mediapipe import EXPRESSION  # noqa: PLC0415

    out = {
        "aed": expression_distance(output.blendshapes[EXPRESSION], driver.blendshapes[EXPRESSION]).item(),
        "apd": rotation_angle(output.rotation, driver.rotation).item(),
        "agd": gaze_distance(gaze(output.blendshapes), gaze(driver.blendshapes)).item(),
    }
    if landmarks:
        out["akd"] = keypoint_distance(output.landmarks[:, :2], driver.landmarks[:, :2]).item()
    return out

