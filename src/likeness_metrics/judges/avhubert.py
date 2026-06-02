"""AV-HuBERT (Shi et al. 2022, ``facebookresearch/av_hubert``) as a judge, in plain PyTorch: no fairseq at runtime.

Yaman et al. (CVPRW 2024) score lip sync with this audio-visual speech model's transformer features (AVS_u,
AVS_m, AVS_v in ``speech.avhubert_sync``). The model: a 3D-conv + ResNet-18 (PReLU) front end on 88 x 88 grey
mouth crops and a linear front end on stacked log filterbanks, each projected to the model width; the two are
concatenated (a missing modality is zeros), layer-normed, projected, and run through a wav2vec 2.0 style
Transformer (convolutional positional embedding, pre-norm layers). ``encode`` returns the final layer, after the
last layer norm, as fairseq's ``extract_finetune`` does. Parameter names follow the checkpoint
(``encoder.w2v_model.*`` in a fine-tuned one), so it loads without renaming; the decoder is ignored.

Inputs follow AV-HuBERT's own preparation:

- video (``preparation/align_mouth.py``): 68-point landmarks, each frame warped by the similarity that maps the
  mean of it and the next 11 frames' points 33, 36, 39, 42, 45 onto the mean face (256 x 256 canvas), a 96 x 96
  patch around the frame's own lips (moved inside the canvas if needed), grey; then the test transform
  (``hubert_dataset``): centre 88 x 88, /255, normalised with 0.421, 0.165. 25 fps.
- audio: 16 kHz, ``python_speech_features.logfbank`` (26 filters, 10 ms hop), 4 frames stacked into one of
  104 values (25 per second), padded or cut to the video's length, each frame layer-normed.

Weights: AV-HuBERT License (non-commercial research); see WEIGHTS.md.
"""

from __future__ import annotations

import pickle

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights
from .._tensor import astensor
from . import cached_judge

#: Indices into ``avsr.points``' 10 points of AV-HuBERT's stable points 33, 36, 39, 42, 45.
STABLE = [1, 2, 3, 4, 5]
WINDOW, PATCH, CROP, CANVAS = 12, 96, 88, 256
MEAN, STD = 0.421, 0.165
STACK = 4  # filterbank frames per video frame


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
        self.relu1, self.relu2 = nn.PReLU(cout), nn.PReLU(cout)
        self.conv2, self.bn2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout)
        self.downsample = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))
        return self.relu2(y + (x if self.downsample is None else self.downsample(x)))


class _Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        for i, (cin, cout, stride) in enumerate([(64, 64, 1), (64, 128, 2), (128, 256, 2), (256, 512, 2)], 1):
            setattr(self, f"layer{i}", nn.Sequential(_Block(cin, cout, stride), _Block(cout, cout, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_avg_pool2d(x, 1).flatten(1)


class _ResEncoder(nn.Module):
    """``(B, 1, T, 88, 88)`` -> ``(B, T, 512)``."""

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False), nn.BatchNorm3d(64), nn.PReLU(64),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        self.trunk = _Trunk()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend3D(x)
        b, c, t = x.shape[:3]
        return self.trunk(x.transpose(1, 2).reshape(b * t, c, *x.shape[3:])).view(b, t, -1)


class _SubModel(nn.Module):
    def __init__(self, din: int, d: int, resnet: bool):
        super().__init__()
        self.resnet = _ResEncoder() if resnet else None
        self.proj = nn.Linear(din, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.resnet(x) if self.resnet is not None else x)  # (B, T, d)


class _PosConv(nn.Module):
    """fairseq's weight-normed (dim 2) grouped conv, ``SamePad`` (drop the last frame for an even kernel), GELU."""

    def __init__(self, d: int, kernel: int, groups: int):
        super().__init__()
        self.weight_g = nn.Parameter(torch.ones(1, 1, kernel))
        self.weight_v = nn.Parameter(torch.zeros(d, d // groups, kernel))
        self.bias = nn.Parameter(torch.zeros(d))
        self.kernel, self.groups = kernel, groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, d, T)
        w = self.weight_v * (self.weight_g / self.weight_v.norm(dim=(0, 1), keepdim=True))
        y = F.conv1d(x, w, self.bias, padding=self.kernel // 2, groups=self.groups)
        return F.gelu(y[..., :-1] if self.kernel % 2 == 0 else y)


class _Layer(nn.Module):
    """fairseq ``TransformerSentenceEncoderLayer``, ``layer_norm_first=True``, GELU."""

    def __init__(self, d: int, heads: int, hidden: int):
        super().__init__()
        self.self_attn = _Attention(d, heads)
        self.self_attn_layer_norm, self.final_layer_norm = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class _Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (p(x).view(b, t, self.h, -1).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        att = ((q * (d // self.h) ** -0.5) @ k.transpose(-2, -1)).softmax(-1)
        return self.out_proj((att @ v).transpose(1, 2).reshape(b, t, d))


class _Encoder(nn.Module):
    def __init__(self, d: int, layers: int, heads: int, hidden: int, conv_pos: int = 128, groups: int = 16):
        super().__init__()
        self.pos_conv = nn.Sequential(_PosConv(d, conv_pos, groups))
        self.layers = nn.ModuleList(_Layer(d, heads, hidden) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class AVHubert(nn.Module):
    """``encode(video, audio)``: video ``(B, T, 1, 88, 88)`` normalised crops and/or audio ``(B, T, 104)``
    stacked filterbanks (``None`` for a missing modality) -> features ``(B, T, d)``. Large: d = 1024, 24
    layers, 16 heads; base: 768, 12, 12."""

    def __init__(self, d: int = 1024, layers: int = 24, heads: int = 16, hidden: int = 4096, audio_dim: int = 104):
        super().__init__()
        self.d = d
        self.feature_extractor_audio = _SubModel(audio_dim, d, resnet=False)
        self.feature_extractor_video = _SubModel(512, d, resnet=True)
        self.layer_norm = nn.LayerNorm(2 * d)
        self.post_extract_proj = nn.Linear(2 * d, d)
        self.encoder = _Encoder(d, layers, heads, hidden)

    def encode(self, video: torch.Tensor | None, audio: torch.Tensor | None) -> torch.Tensor:
        v = None if video is None else self.feature_extractor_video(video.transpose(1, 2))
        a = None if audio is None else self.feature_extractor_audio(audio)
        if v is None and a is None:
            raise ValueError("need video, audio or both")
        a = torch.zeros_like(v) if a is None else a
        v = torch.zeros_like(a) if v is None else v
        return self.encoder(self.post_extract_proj(self.layer_norm(torch.cat([a, v], dim=-1))))


class _Stub:
    """Stands in for any class a fairseq checkpoint pickles besides tensors (its configs): nothing is run."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()


class _Unpickler(pickle.Unpickler):
    _ALLOWED = {("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset")}

    def find_class(self, module: str, name: str):
        if module.startswith("torch") or (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        return _Stub


class _pickle:  # noqa: N801 - torch.load wants a module-like object
    Unpickler = _Unpickler
    load = staticmethod(lambda f, **kw: _Unpickler(f, **kw).load())


def model_state(path) -> dict[str, torch.Tensor]:
    """The model tensors of a fairseq AV-HuBERT checkpoint without fairseq or omegaconf: their config objects
    become inert stubs. Returns names relative to the AV-HuBERT model (``encoder.w2v_model.`` dropped)."""
    ckpt = torch.load(path, map_location="cpu", pickle_module=_pickle, weights_only=False)  # noqa: S614
    sd = ckpt["model"]
    prefix = "encoder.w2v_model." if any(k.startswith("encoder.w2v_model.") for k in sd) else ""
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


@cached_judge("avhubert-large-vsr")
def load(device: torch.device, dtype: torch.dtype) -> AVHubert:
    sd = model_state(weights.path("avhubert-large-vsr"))
    d, layers = sd["post_extract_proj.weight"].shape[0], 1 + max(
        int(k.split(".")[2]) for k in sd if k.startswith("encoder.layers."))
    net = AVHubert(d, layers, heads=d // 64, hidden=sd["encoder.layers.0.fc1.weight"].shape[0])
    keep = {k: v for k, v in sd.items() if k in net.state_dict()}
    net.load_state_dict(keep)
    return net.to(device=device, dtype=dtype).eval().requires_grad_(False)


def mouth_crops(frames, pts) -> torch.Tensor:
    """Normalised grey mouth crops ``(T, 1, 88, 88)`` from frames ``(T, H, W, 3)`` in [0, 1] and
    ``avsr.points`` ``(T, 10, 2)`` per frame (NaN where no face: interpolated)."""
    from ..geometry import umeyama  # noqa: PLC0415
    from .avsr import MEAN_FACE, _fill  # noqa: PLC0415

    frames = astensor(frames)
    t, h, w, _ = frames.shape
    pts = _fill(astensor(pts, device=frames.device, dtype=frames.dtype))
    ref = MEAN_FACE.to(frames)[STABLE]
    r = torch.arange(CANVAS, dtype=frames.dtype, device=frames.device)
    canvas = torch.stack(torch.meshgrid(r, r, indexing="xy"), dim=-1).reshape(-1, 2)
    margin = min(t, WINDOW)
    out, fit = [], None
    for i in range(t):
        if i + margin <= t:  # the reference's queue: frame i and the next margin - 1; the tail keeps the last fit
            fit = umeyama(pts[i:i + margin, STABLE].mean(dim=0), ref)
        src = (canvas - fit.translation) @ fit.rotation / fit.scale
        grid = torch.stack([(2 * src[:, 0] + 1) / w - 1, (2 * src[:, 1] + 1) / h - 1], dim=-1)
        warped = F.grid_sample(frames[i].permute(2, 0, 1)[None], grid.view(1, CANVAS, CANVAS, 2),
                               mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        cx, cy = fit.apply(pts[i, 8:9])[0].tolist()
        half = PATCH // 2
        cx, cy = min(max(cx, half), CANVAS - half), min(max(cy, half), CANVAS - half)
        y0, x0 = round(cy - half), round(cx - half)
        c = (PATCH - CROP) // 2
        patch = warped[:, y0 + c:y0 + c + CROP, x0 + c:x0 + c + CROP]
        grey = 0.299 * patch[0] + 0.587 * patch[1] + 0.114 * patch[2]  # OpenCV's BGR2GRAY
        out.append((grey - MEAN) / STD)
    return torch.stack(out)[:, None]


def audio_features(audio, rate: int, frames: int) -> torch.Tensor:
    """``(frames, 104)``: stacked log filterbanks of 16 kHz samples on the 16-bit integer scale, padded with
    zeros or cut to ``frames``, each frame layer-normed."""
    from .syncnet import logfbank  # noqa: PLC0415

    if rate != 16000:
        raise ValueError(f"AV-HuBERT needs 16 kHz audio, got {rate}")
    a = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(audio)
    fb = logfbank(a.double(), rate).float()  # the reference computes in float64 and keeps float32
    fb = torch.cat([fb, fb.new_zeros((-len(fb)) % STACK, fb.shape[1])]).reshape(-1, STACK * fb.shape[1])
    fb = torch.cat([fb, fb.new_zeros(max(0, frames - len(fb)), fb.shape[1])])[:frames]
    return F.layer_norm(fb, fb.shape[1:])


def encode(video: torch.Tensor | None, audio: torch.Tensor | None) -> torch.Tensor:
    """Final-layer features ``(T, d)`` of one clip: crops ``(T, 1, 88, 88)`` and/or audio ``(T, 104)``."""
    like = video if video is not None else audio
    with torch.no_grad():
        return load(like.device, like.dtype).encode(
            None if video is None else video[None], None if audio is None else audio[None].to(like))[0]

