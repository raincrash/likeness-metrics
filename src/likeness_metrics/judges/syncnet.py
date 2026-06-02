"""SyncNet (Chung and Zisserman 2016) as in ``joonson/syncnet_python``, the network behind LSE-D and LSE-C.

``S`` reproduces ``SyncNetModel.S`` layer for layer, so ``syncnet_v2.model`` loads into it unchanged. Its
inputs follow ``SyncNetInstance.evaluate``: video windows of 5 frames, BGR, 0..255, 224 x 224 (the Wav2Lip
evaluation's resize), at 25 fps; audio windows of 20 MFCC frames (13 coefficients) from 16 kHz audio.
``mfcc`` reimplements ``python_speech_features.mfcc`` with its defaults, which SyncNet's pipeline calls.

Weights: ``likeness-metrics weights fetch syncnet-v2``; the authors do not state a licence for them.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .. import weights
from . import cached_judge

_EPS = torch.finfo(torch.float64).eps


def _mel(hz):
    return 2595 * math.log10(1 + hz / 700)


def _filterbank(nfilt: int, nfft: int, rate: int) -> torch.Tensor:
    mels = torch.linspace(_mel(0), _mel(rate / 2), nfilt + 2, dtype=torch.float64)
    bins = torch.floor((nfft + 1) * (700 * (10 ** (mels / 2595) - 1)) / rate).tolist()
    fb = torch.zeros(nfilt, nfft // 2 + 1, dtype=torch.float64)
    for j in range(nfilt):
        lo, mid, hi = bins[j], bins[j + 1], bins[j + 2]
        for i in range(int(lo), int(mid)):
            fb[j, i] = (i - lo) / (mid - lo)
        for i in range(int(mid), int(hi)):
            fb[j, i] = (hi - i) / (hi - mid)
    return fb


def _frames_power(signal: torch.Tensor, rate: int, nfft: int, winlen: float, winstep: float,
                  preemph: float) -> torch.Tensor:
    x = signal.to(torch.float64).flatten()
    x = torch.cat([x[:1], x[1:] - preemph * x[:-1]])
    flen, fstep = int(math.floor(winlen * rate + 0.5)), int(math.floor(winstep * rate + 0.5))
    n = 1 if len(x) <= flen else 1 + math.ceil((len(x) - flen) / fstep)
    x = torch.cat([x, x.new_zeros((n - 1) * fstep + flen - len(x))])
    return torch.fft.rfft(x.unfold(0, flen, fstep), nfft).abs() ** 2 / nfft


def logfbank(signal: torch.Tensor, rate: int = 16000, *, nfilt: int = 26, nfft: int = 512, winlen: float = 0.025,
             winstep: float = 0.01, preemph: float = 0.97) -> torch.Tensor:
    """Log mel filterbank energies ``(frames, nfilt)``, exactly as ``python_speech_features.logfbank``."""
    feat = _frames_power(signal, rate, nfft, winlen, winstep, preemph) @ _filterbank(nfilt, nfft, rate).T
    return torch.where(feat == 0, _EPS, feat).log()


def mfcc(signal: torch.Tensor, rate: int = 16000, *, numcep: int = 13, nfilt: int = 26, nfft: int = 512,
         winlen: float = 0.025, winstep: float = 0.01, preemph: float = 0.97, lifter: int = 22) -> torch.Tensor:
    """MFCCs ``(frames, numcep)`` of a mono signal, exactly as ``python_speech_features.mfcc`` (its defaults:
    rectangular 25 ms windows every 10 ms, 26 mel filters, liftering 22, c0 replaced by log frame energy).
    The signal is used as given: SyncNet's pipeline passes 16-bit integer samples, not [-1, 1] floats."""
    pspec = _frames_power(signal, rate, nfft, winlen, winstep, preemph)
    energy = pspec.sum(1)
    energy = torch.where(energy == 0, _EPS, energy)
    feat = pspec @ _filterbank(nfilt, nfft, rate).T
    feat = torch.where(feat == 0, _EPS, feat).log()
    k = torch.arange(nfilt, dtype=torch.float64)
    dct = torch.cos(math.pi * k[None, :] * (2 * k[:, None] + 1) / (2 * nfilt))  # DCT-II, orthonormal
    dct[:, 0] *= math.sqrt(1 / nfilt)
    dct[:, 1:] *= math.sqrt(2 / nfilt)
    c = (feat @ dct)[:, :numcep]
    c = c * (1 + lifter / 2 * torch.sin(math.pi * torch.arange(numcep, dtype=torch.float64) / lifter))
    c[:, 0] = energy.log()
    return c


def _fc(out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, out))


class S(nn.Module):
    """``SyncNetModel.S``. ``forward_aud``: ``(N, 1, 13, 20)`` MFCC windows -> ``(N, 1024)``;
    ``forward_lip``: ``(N, 3, 5, 224, 224)`` BGR 0..255 video windows -> ``(N, 1024)``."""

    def __init__(self, num_layers_in_fc_layers: int = 1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(1, 1),
            nn.Conv2d(64, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(), nn.MaxPool2d(3, (1, 2)),
            nn.Conv2d(192, 384, 3, padding=1), nn.BatchNorm2d(384), nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(256, 512, (5, 4)), nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.netfcaud = _fc(num_layers_in_fc_layers)
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, (5, 7, 7), stride=(1, 2, 2)), nn.BatchNorm3d(96), nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
            nn.Conv3d(96, 256, (1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), padding=(0, 1, 1)),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(),
            nn.Conv3d(256, 256, (1, 3, 3), padding=(0, 1, 1)), nn.BatchNorm3d(256), nn.ReLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2)),
            nn.Conv3d(256, 512, (1, 6, 6)), nn.BatchNorm3d(512), nn.ReLU(),
        )
        self.netfclip = _fc(num_layers_in_fc_layers)

    def forward_aud(self, x: torch.Tensor) -> torch.Tensor:
        return self.netfcaud(self.netcnnaud(x).flatten(1))

    def forward_lip(self, x: torch.Tensor) -> torch.Tensor:
        return self.netfclip(self.netcnnlip(x).flatten(1))


@cached_judge("syncnet-v2")
def load(device: torch.device, dtype: torch.dtype) -> S:
    m = S()
    m.load_state_dict(torch.load(weights.path("syncnet-v2"), map_location="cpu", weights_only=True))
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False)
