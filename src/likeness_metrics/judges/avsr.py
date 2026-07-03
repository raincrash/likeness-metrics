"""Auto-AVSR's visual speech recognition encoder (Ma et al. 2023, ``mpc001/auto_avsr``) as a judge, in PyTorch.

LipScore (KeyFace, Bigata et al. 2025) compares this lip-reading network's encoder features of the generated
and the real video. The encoder is a 3D-conv + ResNet-18 front end per frame and a 12-layer Conformer (768 wide,
relative positional attention), the ``vsr_trlrs2lrs3vox2avsp_base`` model; only the encoder is used, the
decoder and CTC weights are ignored. Layer names follow the checkpoint, so it loads without renaming.

Mouth crops follow the preparation KeyFace's LipScore uses (Auto-AVSR's ``detectors/retinaface/video_process``):
68-point landmarks smoothed over up to 13 frames, a similarity from 8 stable points onto Auto-AVSR's mean face in
a 256 x 256 canvas, a 96 x 96 patch around the lips' centre, then the test transform: centre 88 x 88, grey,
normalised. Differences from the reference: it fits the similarity with OpenCV's LMedS, this with least
squares; it warps to uint8, this stays in floating point. MediaPipe landmarks can stand in for the 68 points
(``points(..., scheme="mediapipe")``). Weights: research use only (see WEIGHTS.md).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from .._tensor import astensor
from . import cached_judge

#: Auto-AVSR's ``20words_mean_face.npy`` at the 68-point indices it aligns on (``STABLE``), in its 256 x 256
#: canvas: nose bridge and base, eye corners, mouth corners.
MEAN_FACE = torch.tensor([[128.48854473271905, 106.92459505614299], [128.87017960974802, 137.30253355584708],
                          [92.52245552947952, 94.36876013925871], [112.7724172413806, 94.94360869870115],
                          [145.52511509158018, 94.5349986248377], [166.67710071343456, 93.56562295717796],
                          [107.16760614090083, 157.19606764242243], [152.19284005377082, 156.98711116207943]],
                         dtype=torch.float64)
STABLE = (28, 33, 36, 39, 42, 45, 48, 54)
#: MediaPipe Face Landmarker indices nearest to ``STABLE``.
MEDIAPIPE_STABLE = (6, 2, 33, 133, 362, 263, 61, 291)
MEDIAPIPE_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
                  78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
CANVAS, PATCH, CROP, WINDOW = 256, 96, 88, 12
MEAN, STD = 0.421, 0.165


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
        self.conv2, self.bn2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.silu(y + (x if self.downsample is None else self.downsample(x)))


class _Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        chans = [(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)]
        for i, (cin, cout, stride) in enumerate(chans, 1):
            setattr(self, f"layer{i}", nn.Sequential(_Block(cin, cout, stride), _Block(cout, cout, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class _Frontend(nn.Module):
    """``Conv3dResNet``: ``(B, T, 1, 88, 88)`` -> ``(B, T, 512)``."""

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(64), nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.trunk = _Trunk()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x = self.frontend3D(x.transpose(1, 2))  # (B, 64, T, H, W)
        t = x.shape[2]
        x = self.trunk(x.transpose(1, 2).reshape(b * t, *x.shape[1:2], *x.shape[3:]))
        return x.view(b, t, -1)


class _FeedForward(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(torch.relu(self.w_1(x)))


class _RelAttention(nn.Module):
    """ESPnet's ``RelPositionMultiHeadedAttention`` (Transformer-XL relative positions, ``rel_shift``)."""

    def __init__(self, heads: int, d: int):
        super().__init__()
        self.h, self.d_k = heads, d // heads
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(d, d) for _ in range(4))
        self.linear_pos = nn.Linear(d, d, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(heads, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(heads, self.d_k))

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, self.h, self.d_k)
        k = self.linear_k(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(x).view(b, t, self.h, self.d_k).transpose(1, 2)
        p = self.linear_pos(pos).view(pos.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        ac = (q + self.pos_bias_u).transpose(1, 2) @ k.transpose(-2, -1)
        bd = (q + self.pos_bias_v).transpose(1, 2) @ p.transpose(-2, -1)  # (B, H, T, 2T-1)
        padded = torch.cat([bd.new_zeros(*bd.shape[:3], 1), bd], dim=-1).view(b, self.h, 2 * t, t)
        bd = padded[:, :, 1:].reshape(b, self.h, t, 2 * t - 1)[..., :t]
        attn = torch.softmax((ac + bd) / math.sqrt(self.d_k), dim=-1)
        return self.linear_out((attn @ v).transpose(1, 2).reshape(b, t, -1))


class _ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(d, 2 * d, 1)
        self.depthwise_conv = nn.Conv1d(d, d, kernel, padding=(kernel - 1) // 2, groups=d)
        self.norm = nn.BatchNorm1d(d)
        self.pointwise_cov2 = nn.Conv1d(d, d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), dim=1)
        x = F.silu(self.norm(self.depthwise_conv(x)))
        return self.pointwise_cov2(x).transpose(1, 2)


def _norm(d: int) -> nn.LayerNorm:
    return nn.LayerNorm(d, eps=1e-12)


class _ConformerLayer(nn.Module):
    """ESPnet ``EncoderLayer`` with macaron feed-forwards and the convolution module, pre-norm."""

    def __init__(self, d: int = 768, heads: int = 12, hidden: int = 3072, kernel: int = 31):
        super().__init__()
        self.self_attn = _RelAttention(heads, d)
        self.feed_forward, self.feed_forward_macaron = _FeedForward(d, hidden), _FeedForward(d, hidden)
        self.conv_module = _ConvModule(d, kernel)
        self.norm_ff, self.norm_mha, self.norm_ff_macaron = _norm(d), _norm(d), _norm(d)
        self.norm_conv, self.norm_final = _norm(d), _norm(d)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward_macaron(self.norm_ff_macaron(x))
        x = x + self.self_attn(self.norm_mha(x), pos)
        x = x + self.conv_module(self.norm_conv(x))
        x = x + 0.5 * self.feed_forward(self.norm_ff(x))
        return self.norm_final(x)


class _Conformer(nn.Module):
    def __init__(self, d: int = 768, layers: int = 12):
        super().__init__()
        self.encoders = nn.ModuleList(_ConformerLayer(d) for _ in range(layers))
        self.after_norm = _norm(d)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        for layer in self.encoders:
            x = layer(x, pos)
        return self.after_norm(x)


def rel_positions(t: int, d: int, like: torch.Tensor) -> torch.Tensor:
    """ESPnet's ``RelPositionalEncoding`` for ``t`` frames: ``(1, 2t - 1, d)``, positions ``t-1 .. -(t-1)``,
    computed in float32 as the reference does."""
    pos = torch.arange(t - 1, -t, -1, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
    pe = torch.zeros(2 * t - 1, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe[None].to(like)


class VisualEncoder(nn.Module):
    """``(B, T, 1, 88, 88)`` normalised grey mouth crops -> encoder features ``(B, T, 768)``."""

    def __init__(self):
        super().__init__()
        self.frontend = _Frontend()
        self.proj_encoder = nn.Linear(512, 768)
        self.encoder = _Conformer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_encoder(self.frontend(x)) * math.sqrt(768)
        return self.encoder(x, rel_positions(x.shape[1], 768, x))


@cached_judge("auto-avsr-vsr")
def load(device: torch.device, dtype: torch.dtype) -> VisualEncoder:
    sd = torch.load(weights.path("auto-avsr-vsr"), map_location="cpu", weights_only=True)
    net = VisualEncoder()
    net.load_state_dict({k: v for k, v in sd.items() if k.startswith(("frontend.", "proj_encoder.", "encoder."))})
    return net.to(device=device, dtype=dtype).eval().requires_grad_(False)


def points(landmarks, scheme: str = "68") -> torch.Tensor:
    """The points the crop needs, ``(..., 10, 2)``: the 8 ``STABLE`` points, the lips' mean (68-point 48-67) and
    the whole face's mean, from 68-point (``scheme="68"``, as the reference) or MediaPipe landmarks."""
    if scheme not in ("68", "mediapipe"):
        raise ValueError(f'scheme must be "68" or "mediapipe", got {scheme!r}')
    lm = astensor(landmarks)[..., :2]
    stable, lips = (STABLE, list(range(48, 68))) if scheme == "68" else (MEDIAPIPE_STABLE, MEDIAPIPE_LIPS)
    return torch.cat([lm[..., list(stable), :], lm[..., lips, :].mean(-2, keepdim=True),
                      lm.mean(-2, keepdim=True)], dim=-2)


def _fill(pts: torch.Tensor) -> torch.Tensor:
    """The reference's ``interpolate_landmarks``: missing frames (NaN) linearly interpolated between detected
    ones, and held at the ends."""
    ok = torch.isfinite(pts).all(dim=(-2, -1))
    if not ok.any():
        raise ValueError("no frame has a face")
    idx = ok.nonzero()[:, 0]
    out = pts.clone()
    for t in range(pts.shape[0]):
        if ok[t]:
            continue
        before, after = idx[idx < t], idx[idx > t]
        if len(before) and len(after):
            a, b = int(before[-1]), int(after[0])
            out[t] = pts[a] + (t - a) / (b - a) * (pts[b] - pts[a])
        else:
            out[t] = pts[int(before[-1] if len(before) else after[0])]
    return out


def mouth_crops(frames, pts) -> torch.Tensor:
    """Normalised grey mouth crops ``(T, 1, 88, 88)`` from frames ``(T, H, W, 3)`` in [0, 1] and ``points``
    ``(T, 10, 2)`` per frame (NaN where no face was found)."""
    from ..geometry import umeyama  # noqa: PLC0415

    frames = astensor(frames)
    t, h, w, _ = frames.shape
    pts = _fill(astensor(pts, device=frames.device, dtype=frames.dtype))
    ref = MEAN_FACE.to(frames)
    r = torch.arange(CANVAS, dtype=frames.dtype, device=frames.device)
    canvas = torch.stack(torch.meshgrid(r, r, indexing="xy"), dim=-1).reshape(-1, 2)
    out = []
    for i in range(t):
        m = min(WINDOW // 2, i, t - 1 - i)
        smooth = pts[i - m:i + m + 1, :9].mean(dim=0)
        smooth = smooth + pts[i, 9] - pts[i - m:i + m + 1, 9].mean(dim=0)  # keep the frame's own face centre
        fit = umeyama(smooth[:8], ref)
        src = (canvas - fit.translation) @ fit.rotation / fit.scale  # canvas pixel -> image pixel
        grid = torch.stack([(2 * src[:, 0] + 1) / w - 1, (2 * src[:, 1] + 1) / h - 1], dim=-1)
        warped = F.grid_sample(frames[i].permute(2, 0, 1)[None], grid.view(1, CANVAS, CANVAS, 2),
                               mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        cx, cy = fit.apply(smooth[8:9])[0].tolist()  # the lips' centre in the canvas
        half = PATCH // 2  # clamp the centre, not the corners: the patch must stay PATCH x PATCH
        cx, cy = min(max(cx, half), CANVAS - half), min(max(cy, half), CANVAS - half)
        y0, x0 = round(cy - half), round(cx - half)
        c = (PATCH - CROP) // 2  # CenterCrop
        patch = warped[:, y0 + c:y0 + c + CROP, x0 + c:x0 + c + CROP]
        grey = 0.2989 * patch[0] + 0.587 * patch[1] + 0.114 * patch[2]  # torchvision's Grayscale
        out.append((grey - MEAN) / STD)
    return torch.stack(out)[:, None]


def features(crops: torch.Tensor) -> torch.Tensor:
    """Encoder features ``(T, 768)`` of one video's crops ``(T, 1, 88, 88)`` (from ``mouth_crops``)."""
    with torch.no_grad():
        return load(crops.device, crops.dtype)(crops[None])[0]
