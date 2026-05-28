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


@cached_judge("arcface-buffalo-l")
def load(device: torch.device, dtype: torch.dtype) -> OnnxModule:
    folder = weights.path("arcface-buffalo-l")
    converted = folder / "w600k_r50.pt"
    if not converted.exists():
        convert(folder / "w600k_r50.onnx", converted)
    return OnnxModule.load(converted).to(device=device, dtype=dtype).eval().requires_grad_(False)


def align(images: torch.Tensor, keypoints: torch.Tensor, size: int = 112) -> torch.Tensor:
    """Crops ``(N, size, size, 3)`` from images ``(N, H, W, 3)`` and keypoints ``(N, 5, 2)`` (pixels)."""
    n, h, w, _ = images.shape
    dst = TEMPLATE.to(images) * (size / 112)
    out_xy = torch.stack(torch.meshgrid(torch.arange(size, dtype=images.dtype, device=images.device),
                                        torch.arange(size, dtype=images.dtype, device=images.device),
                                        indexing="xy"), dim=-1).reshape(-1, 2)  # (size*size, 2), x then y
    grids = []
    for i in range(n):
        # norm_crop's M: least-squares similarity from the image keypoints onto the template; then invert it
        t = umeyama(keypoints[i].to(images), dst)
        src = (out_xy - t.translation) @ t.rotation / t.scale  # crop pixel -> image pixel
        gx = (2 * src[:, 0] + 1) / w - 1  # pixel index -> grid_sample coordinate (align_corners=False)
        gy = (2 * src[:, 1] + 1) / h - 1
        grids.append(torch.stack([gx, gy], dim=-1).reshape(size, size, 2))
    crops = F.grid_sample(images.permute(0, 3, 1, 2), torch.stack(grids), mode="bilinear",
                          padding_mode="zeros", align_corners=False)
    return crops.permute(0, 2, 3, 1)


def embed_crops(crops: torch.Tensor) -> torch.Tensor:
    """Unit-length 512-d embeddings of aligned 112 x 112 RGB crops ``(N, 112, 112, 3)`` in [0, 1]."""
    model = load(crops.device, crops.dtype)
    x = (crops * 255 - 127.5) / 127.5
    e = model(x.permute(0, 3, 1, 2))
    return e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
