"""Deep3DFaceRecon (Deng et al. 2019, ``sicxu/Deep3DFaceRecon_pytorch``) as a judge: 3DMM coefficients from
one face image, in PyTorch.

A ResNet-50 regresses 257 Basel Face Model 2009 coefficients: identity (80), expression (64), texture (80),
rotation (3), lighting (27), translation (3). The identity coefficients describe the face's 3D shape, so their
cosine similarity is an identity score that, unlike ArcFace, ignores skin and hair. Faces are aligned as the
reference ``util/preprocess.align_img`` does: an orthographic fit of five keypoints to the mean face's
(``POS``), scale so the face is 102 / s, a 224 x 224 crop. The reference resizes with PIL's bicubic filter;
this uses torch's antialiased bicubic, which differs slightly. Weights: research use only (see WEIGHTS.md).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from . import cached_judge

#: The mean face's five keypoints (image-left eye centre, image-right eye centre, nose tip, image-left and
#: image-right mouth corners), from the reference's ``BFM/similarity_Lm3D_all.mat`` via ``load_lm3d``.
LM3D = torch.tensor([
    [-0.3114865720272064, 0.29036077857017517, 0.13377952575683594],
    [0.30979886651039124, 0.289720356464386, 0.1317952573299408],
    [0.00325349881313741, -0.04617932438850403, 0.5524424314498901],
    [-0.25216928124427795, -0.3813391625881195, 0.22405731678009033],
    [0.24846619367599487, -0.38128235936164856, 0.22235769033432007],
], dtype=torch.float64)
#: The same five points in MediaPipe's 478: eye-corner midpoints (pairs), nose tip, mouth corners.
MEDIAPIPE_FIVE = [(33, 133), (362, 263), 1, 61, 291]
SIZE, RESCALE = 224, 102.0
#: Output layout: name -> slice of the 257 coefficients.
COEFFS = {"identity": slice(0, 80), "expression": slice(80, 144), "texture": slice(144, 224),
          "angles": slice(224, 227), "lighting": slice(227, 254), "translation": slice(254, 257)}


class _Bottleneck(nn.Module):
    def __init__(self, cin: int, width: int, stride: int):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, width, 1, bias=False), nn.BatchNorm2d(width)
        self.conv2, self.bn2 = nn.Conv2d(width, width, 3, stride, 1, bias=False), nn.BatchNorm2d(width)
        self.conv3, self.bn3 = nn.Conv2d(width, width * 4, 1, bias=False), nn.BatchNorm2d(width * 4)
        self.downsample = None
        if stride != 1 or cin != width * 4:
            self.downsample = nn.Sequential(nn.Conv2d(cin, width * 4, 1, stride, bias=False),
                                            nn.BatchNorm2d(width * 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = F.relu(self.bn2(self.conv2(y)))
        y = self.bn3(self.conv3(y))
        return F.relu(y + (x if self.downsample is None else self.downsample(x)))


class _ResNet50(nn.Module):
    """torchvision's ResNet-50 without its classifier: ``(N, 3, H, W) -> (N, 2048, 1, 1)``."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64)
        cin, layers = 64, []
        for width, blocks, stride in ((64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)):
            layers.append(nn.Sequential(*[_Bottleneck(cin if i == 0 else width * 4, width, stride if i == 0 else 1)
                                          for i in range(blocks)]))
            cin = width * 4
        self.layer1, self.layer2, self.layer3, self.layer4 = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_avg_pool2d(x, 1)


class ReconNet(nn.Module):
    """The reference's ``ReconNetWrapper(net_recon="resnet50")``: images ``(N, 3, 224, 224)`` in [0, 1]
    -> coefficients ``(N, 257)``."""

    def __init__(self):
        super().__init__()
        self.backbone = _ResNet50()
        self.final_layers = nn.ModuleList(nn.Conv2d(2048, n, 1) for n in (80, 64, 80, 3, 27, 2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.backbone(x)
        return torch.cat([layer(f) for layer in self.final_layers], dim=1).flatten(1)


@cached_judge("deep3dface")
def load(device: torch.device, dtype: torch.dtype) -> ReconNet:
    ckpt = torch.load(weights.path("deep3dface"), map_location="cpu", weights_only=True)
    net = ReconNet()
    net.load_state_dict(ckpt["net_recon"])
    return net.to(device=device, dtype=dtype).eval().requires_grad_(False)


def pos(keypoints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's ``POS``: least-squares orthographic fit of ``LM3D`` to five 2D keypoints ``(5, 2)``,
    y pointing up. Returns the translation ``(2,)`` and scale."""
    x = LM3D.to(keypoints)
    a = torch.zeros(10, 8, dtype=keypoints.dtype, device=keypoints.device)
    a[0::2, 0:3], a[0::2, 3] = x, 1
    a[1::2, 4:7], a[1::2, 7] = x, 1
    k = torch.linalg.lstsq(a.cpu(), keypoints.reshape(10, 1).cpu()).solution.to(keypoints)[:, 0]
    s = (torch.linalg.vector_norm(k[0:3]) + torch.linalg.vector_norm(k[4:7])) / 2
    return torch.stack([k[3], k[7]]), s


def align(image: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
    """The reference's ``align_img``: one image ``(H, W, 3)`` and its five keypoints ``(5, 2)`` (pixels, y down)
    -> the 224 x 224 crop ``(224, 224, 3)`` the network expects."""
    h0, w0 = image.shape[:2]
    lm = keypoints.clone()
    lm[:, 1] = h0 - 1 - lm[:, 1]  # the reference flips y before fitting
    t, s = pos(lm)
    s = RESCALE / s
    w, h = int(w0 * float(s)), int(h0 * float(s))  # numpy astype(int32) truncates, as int() does
    left = int(w / 2 - SIZE / 2 + float((t[0] - w0 / 2) * s))
    up = int(h / 2 - SIZE / 2 + float((h0 / 2 - t[1]) * s))
    x = F.interpolate(image.permute(2, 0, 1)[None], size=(h, w), mode="bicubic", align_corners=False,
                      antialias=True)[0].clamp(0, 1)
    pad = SIZE  # PIL's crop fills outside the image with black
    x = F.pad(x, (pad, pad, pad, pad))
    return x[:, up + pad:up + pad + SIZE, left + pad:left + pad + SIZE].permute(1, 2, 0)


def coefficients(crops: torch.Tensor) -> torch.Tensor:
    """All 257 coefficients ``(N, 257)`` of aligned crops ``(N, 224, 224, 3)`` in [0, 1]."""
    return load(crops.device, crops.dtype)(crops.permute(0, 3, 1, 2))
