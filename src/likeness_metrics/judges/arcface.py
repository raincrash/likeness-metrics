"""ArcFace identity embeddings (insightface ``buffalo_l``: IResNet-50 trained on WebFace600K), in PyTorch.

The ONNX graph is executed in PyTorch (see ``_onnx``), converted once on first use. Faces are aligned like
insightface's ``norm_crop``: a similarity transform from five keypoints (eye centres, nose tip, mouth corners)
onto the standard 112 x 112 template, then bilinear resampling. insightface resamples with OpenCV's
fixed-point bilinear filter; ``grid_sample`` here differs from it by well under one grey level.

Licence: insightface's pretrained models are for non-commercial research only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import weights
from ..geometry import umeyama
from . import cached_judge
from ._onnx import OnnxModule, convert

#: insightface's ``arcface_dst``: where the five keypoints land in the 112 x 112 crop (image-left eye first).
TEMPLATE = torch.tensor([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], dtype=torch.float64)
#: The same five points in MediaPipe Face Landmarker's 478: iris centres, nose tip, mouth corners.
MEDIAPIPE_FIVE = [468, 473, 1, 61, 291]
#: insightface's older per-pose 112 x 112 templates (``recognition/arcface_mxnet/common/face_align.py``: left
#: profile, left, frontal, right, right profile). ``"multipose"`` alignment uses whichever fits the face best.
POSE_TEMPLATES = torch.tensor([
    [[51.642, 50.115], [57.617, 49.990], [35.740, 69.007], [51.157, 89.050], [57.025, 89.702]],
    [[45.031, 50.118], [65.568, 50.872], [39.677, 68.111], [45.177, 86.190], [64.246, 86.758]],
    [[39.730, 51.138], [72.270, 51.138], [56.000, 68.493], [42.463, 87.010], [69.537, 87.010]],
    [[46.845, 50.872], [67.382, 50.118], [72.737, 68.111], [48.167, 86.758], [67.236, 86.190]],
    [[54.796, 49.990], [60.771, 50.115], [76.673, 69.007], [55.388, 89.702], [61.257, 89.050]],
], dtype=torch.float64)
#: How faces are cut out for ArcFace (see ``crops``).
ALIGNMENTS = ("arcface", "arcface-128", "multipose", "box")
#: ``"box"``: side of the square around the five keypoints, in multiples of their larger extent.
BOX_SCALE = 2.0


@cached_judge("arcface-buffalo-l")
def load(device: torch.device, dtype: torch.dtype) -> OnnxModule:
    folder = weights.path("arcface-buffalo-l")
    converted = folder / "w600k_r50.pt"
    if not converted.exists():
        convert(folder / "w600k_r50.onnx", converted)
    return OnnxModule.load(converted).to(device=device, dtype=dtype).eval().requires_grad_(False)


def _sample(images: torch.Tensor, src: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinear samples at image pixel coordinates ``src`` ``(N, size*size, 2)`` (zeros outside)."""
    h, w = images.shape[1:3]
    g = torch.stack([(2 * src[..., 0] + 1) / w - 1, (2 * src[..., 1] + 1) / h - 1], dim=-1)
    out = F.grid_sample(images.permute(0, 3, 1, 2), g.reshape(-1, size, size, 2), mode="bilinear",
                        padding_mode="zeros", align_corners=False)
    return out.permute(0, 2, 3, 1)


def _grid(size: int, like: torch.Tensor) -> torch.Tensor:
    r = torch.arange(size, dtype=like.dtype, device=like.device)
    return torch.stack(torch.meshgrid(r, r, indexing="xy"), dim=-1).reshape(-1, 2)  # x then y


def align(images: torch.Tensor, keypoints: torch.Tensor, size: int = 112, template=None) -> torch.Tensor:
    """Crops ``(N, size, size, 3)`` from images ``(N, H, W, 3)`` and keypoints ``(N, 5, 2)`` (pixels):
    insightface's ``norm_crop``, onto ``template`` (``(5, 2)`` or per image ``(N, 5, 2)``, in ``size``
    pixels; default the ArcFace template scaled to ``size``)."""
    n = images.shape[0]
    if template is None:
        template = TEMPLATE * (size / 112)
    dst = torch.as_tensor(template).to(images).expand(n, 5, 2)
    out_xy = _grid(size, images)
    src = []
    for i in range(n):
        # norm_crop's M: least-squares similarity from the image keypoints onto the template; then invert it
        t = umeyama(keypoints[i].to(images), dst[i])
        src.append((out_xy - t.translation) @ t.rotation / t.scale)  # crop pixel -> image pixel
    return _sample(images, torch.stack(src), size)


def _multipose_templates(keypoints: torch.Tensor) -> torch.Tensor:
    """Per face, the pose template insightface's ``mode != "arcface"`` picks: least summed distance after the
    best similarity fit."""
    out = []
    for k in keypoints:
        errs = []
        for tpl in POSE_TEMPLATES.to(k):
            t = umeyama(k, tpl)
            moved = t.scale * k @ t.rotation.mT + t.translation
            errs.append(torch.linalg.vector_norm(moved - tpl, dim=-1).sum())
        out.append(POSE_TEMPLATES.to(k)[int(torch.stack(errs).argmin())])
    return torch.stack(out)


def crops(images: torch.Tensor, keypoints: torch.Tensor, alignment: str = "arcface") -> torch.Tensor:
    """112 x 112 ArcFace inputs ``(N, 112, 112, 3)`` cut out one of several ways:

    - ``"arcface"``: insightface ``norm_crop`` onto the ArcFace template (what the model was trained on).
    - ``"arcface-128"``: insightface's 128-pixel convention (the template shifted 8 px right in a 128 x 128
      crop, as ``estimate_norm(image_size=128)``), resized to 112: a looser crop, as face-swapping code uses.
    - ``"multipose"``: insightface's older five pose templates, the best-fitting one per face.
    - ``"box"``: no alignment: a square of ``BOX_SCALE`` times the keypoints' larger extent, centred on
      them, resized to 112. Roll and scale are not normalised: what scoring plain face crops measures.
    """
    k = keypoints.to(images)
    if alignment == "arcface":
        return align(images, k)
    if alignment == "multipose":
        return align(images, k, template=_multipose_templates(k))
    if alignment == "arcface-128":
        big = align(images, k, size=128, template=TEMPLATE + torch.tensor([8.0, 0.0], dtype=torch.float64))
        return F.interpolate(big.permute(0, 3, 1, 2), size=(112, 112), mode="bilinear",
                             align_corners=False).permute(0, 2, 3, 1)
    if alignment == "box":
        lo, hi = k.amin(dim=1), k.amax(dim=1)
        side = BOX_SCALE * (hi - lo).amax(dim=-1)
        x0 = (lo + hi) / 2 - side[:, None] / 2
        src = x0[:, None] + (_grid(112, images) + 0.5) * (side / 112)[:, None, None] - 0.5
        return _sample(images, src, 112)
    raise ValueError(f"alignment must be one of {ALIGNMENTS}, not {alignment!r}")


def embed_crops(crops: torch.Tensor) -> torch.Tensor:
    """Unit-length 512-d embeddings of aligned 112 x 112 RGB crops ``(N, 112, 112, 3)`` in [0, 1]."""
    model = load(crops.device, crops.dtype)
    x = (crops * 255 - 127.5) / 127.5
    e = model(x.permute(0, 3, 1, 2))
    return e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
