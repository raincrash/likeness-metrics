"""Speech: does the mouth match what is said?

Talking video (2D), scored by SyncNet as in the Wav2Lip evaluation:

- LSE-D: the smallest mean audio-video embedding distance over offsets of +-``vshift`` frames (lower is better).
- LSE-C: confidence, the median of those mean distances minus the smallest (higher is better).
- AV offset: the offset in frames at the smallest distance (0 is in sync; positive: audio leads).
- LMD: mouth-landmark distance between the output and the ground-truth video (needs paired GT).
- LipScore (KeyFace): mean over frames of the cosine similarity of a lip-reading network's (Auto-AVSR)
  encoder features of the output and the ground-truth video (needs paired GT; higher is better).
- AVS_u, AVS_m, AVS_v (Yaman et al. 2024): AV-HuBERT feature similarity of output lips vs audio, of output vs
  ground truth with audio, and of output vs ground-truth lips (``avhubert_sync``; higher is better).

3D meshes (needs ground-truth mesh sequences in the same topology):

- LVE (lip vertex error): per frame, the largest lip-vertex error, averaged over frames (FaceFormer,
  CodeTalker). As in their code the error is the *squared* L2 distance; ``squared=False`` gives plain L2.
- FDD (upper-face dynamics deviation, CodeTalker): how much the variation over time of upper-face motion
  differs between ground truth and prediction.

Video for SyncNet: frames at 25 fps, ideally face crops (``crop_faces``). Audio: 16 kHz mono samples on the
16-bit integer scale (``read_wav`` returns that).
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._tensor import astensor, indices, pair

SYNCNET_FPS, SYNCNET_RATE = 25, 16000


def read_wav(path: str | Path) -> tuple[torch.Tensor, int]:
    """A 16-bit PCM WAV as ``(samples, rate)``, channels averaged, values on the int16 scale."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM, got {8 * w.getsampwidth()}-bit")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
        data = data.reshape(-1, w.getnchannels()).mean(axis=1)
        return torch.from_numpy(data), w.getframerate()


@dataclass(frozen=True)
class Sync:
    """SyncNet's reading of one clip: ``distance`` is LSE-D, ``confidence`` is LSE-C."""

    offset: int
    confidence: float
    distance: float
    frames: int  # 5-frame windows scored


def crop_faces(frames, tracker=None, scale: float = 0.4, smooth: int = 13) -> torch.Tensor:
    """Face crops ``(T, 224, 224, 3)`` the way syncnet_python's pipeline cuts them, around MediaPipe's face box.

    syncnet_python takes S3FD boxes, median-filters their centre and size over ``smooth`` frames, pads the frame
    with grey 110/255 and crops ``[cy - s, cy + s(1 + 2 scale)] x [cx - s(1 + scale), cx + s(1 + scale)]`` with
    ``s`` half the box size. Here the box is the extent of MediaPipe's face landmarks, so crops sit close to,
    not exactly on, the original pipeline's. Frames without a face reuse the nearest found box.
    """
    from .control import read  # noqa: PLC0415

    x = astensor(frames)
    faces = read(list(x), tracker)
    boxes = [None if f is None else (f.landmarks[:, 0].min(), f.landmarks[:, 1].min(),
                                     f.landmarks[:, 0].max(), f.landmarks[:, 1].max()) for f in faces]
    found = [i for i, b in enumerate(boxes) if b is not None]
    if not found:
        raise ValueError("no face found in any frame")
    filled = [boxes[min(found, key=lambda j: abs(j - i))] for i in range(len(boxes))]
    b = torch.tensor([[float(v) for v in bb] for bb in filled], dtype=torch.float64)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    s = torch.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) / 2

    def med(v):
        if smooth <= 1 or len(v) < 2:
            return v
        k = min(smooth, len(v))
        k -= 1 - k % 2  # odd, so the median is centred on its frame
        p = F.pad(v[None, None], (k // 2, k // 2), mode="replicate")[0, 0]
        return p.unfold(0, k, 1).median(dim=1).values

    cx, cy, s = med(cx), med(cy), med(s)
    out = []
    for t in range(x.shape[0]):
        pad = int(s[t] * (1 + 2 * scale))
        frame = F.pad(x[t].permute(2, 0, 1), (pad, pad, pad, pad), value=110 / 255)
        my, mx = cy[t] + pad, cx[t] + pad
        face = frame[:, int(my - s[t]):int(my + s[t] * (1 + 2 * scale)),
                     int(mx - s[t] * (1 + scale)):int(mx + s[t] * (1 + scale))]
        out.append(F.interpolate(face[None], size=(224, 224), mode="bilinear", align_corners=False)[0])
    return torch.stack(out).permute(0, 2, 3, 1)


def _points(x: torch.Tensor, landmarks, scheme: str, tracker) -> torch.Tensor:
    """``avsr.points`` per frame: from the given landmarks, or MediaPipe's (NaN where no face is found)."""
    from .control import read  # noqa: PLC0415
    from .judges import avsr  # noqa: PLC0415

    if landmarks is None:
        faces = read(list(x), tracker)
        landmarks = torch.stack([torch.full((478, 2), float("nan"), dtype=torch.float64) if f is None
                                 else astensor(f.landmarks)[:, :2].cpu() for f in faces])
        scheme = "mediapipe"
    return avsr.points(landmarks, scheme)


def lipscore(pred, gt, *, pred_landmarks=None, gt_landmarks=None, scheme: str = "mediapipe",
             tracker=None, device: str | torch.device = "cpu") -> float:
    """LipScore of one clip pair: frames ``(T, H, W, 3)`` RGB in [0, 1], same length and frame rate (25 fps,
    as Auto-AVSR was trained). Landmarks per frame ``(T, K, 2)`` in pixels (NaN where no face), 68-point or
    MediaPipe (``scheme``); found with MediaPipe when not given. Float64 on CPU, float32 on MPS."""
    from .judges import avsr  # noqa: PLC0415

    feats = []
    for frames, lm in ((pred, pred_landmarks), (gt, gt_landmarks)):
        x = astensor(frames, device=torch.device(device))
        feats.append(avsr.features(avsr.mouth_crops(x, _points(x, lm, scheme, tracker))))
    if feats[0].shape != feats[1].shape:
        raise ValueError(f"pred and gt need the same number of frames, got {len(feats[0])} and {len(feats[1])}")
    return float(F.cosine_similarity(feats[0], feats[1], dim=-1).mean())


def avhubert_sync(pred, audio, rate: int = SYNCNET_RATE, *, gt=None, pred_landmarks=None, gt_landmarks=None,
                  scheme: str = "mediapipe", tracker=None, device: str | torch.device = "cpu") -> dict[str, float]:
    """AV-HuBERT lip-sync scores (Yaman et al. 2024), each the mean over frames of a cosine similarity of
    AV-HuBERT's final transformer features:

    - ``avs_u``: the output's lips alone vs the audio alone (no ground truth needed);
    - ``avs_m``: output lips + audio vs ground-truth lips + the same audio (needs ``gt``);
    - ``avs_v``: the output's lips alone vs the ground truth's lips alone (needs ``gt``).

    Frames ``(T, H, W, 3)`` RGB in [0, 1] at 25 fps; ``audio`` 16 kHz mono samples on the 16-bit integer scale
    (``read_wav``). Landmarks as in ``lipscore``. Float64 on CPU, float32 on MPS."""
    from .judges import avhubert  # noqa: PLC0415

    def crops(frames, lm):
        x = astensor(frames, device=torch.device(device))
        return avhubert.mouth_crops(x, _points(x, lm, scheme, tracker))

    v = crops(pred, pred_landmarks)
    a = avhubert.audio_features(audio, rate, len(v)).to(v)
    cos = lambda p, q: float(F.cosine_similarity(p, q, dim=-1).mean())  # noqa: E731
    out = {"avs_u": cos(avhubert.encode(v, None), avhubert.encode(None, a))}
    if gt is not None:
        g = crops(gt, gt_landmarks)
        if g.shape != v.shape:
            raise ValueError(f"pred and gt need the same number of frames, got {len(v)} and {len(g)}")
        out["avs_m"] = cos(avhubert.encode(v, a), avhubert.encode(g, a))
        out["avs_v"] = cos(avhubert.encode(v, None), avhubert.encode(g, None))
    return out


def sync(frames, audio, rate: int = SYNCNET_RATE, *, vshift: int = 15, device: str | torch.device = "cpu",
         batch_size: int = 20) -> Sync:
    """SyncNet LSE-D, LSE-C and offset of one clip. ``frames``: ``(T, H, W, 3)`` RGB in [0, 1] at 25 fps
    (resized to 224 x 224 here); ``audio``: samples at ``rate`` = 16 kHz."""
    from .judges.syncnet import load, mfcc  # noqa: PLC0415

    if rate != SYNCNET_RATE:
        raise ValueError(f"SyncNet needs {SYNCNET_RATE} Hz audio, got {rate}; resample (e.g. ffmpeg -ar 16000)")
    if vshift < 0:
        raise ValueError(f"vshift must be >= 0, got {vshift}")
    if (audio.ndim if isinstance(audio, torch.Tensor) else np.ndim(audio)) != 1:
        raise ValueError("audio must be mono samples (N,); read_wav averages channels")
    dev = torch.device(device)
    dtype = torch.float32
    model = load(dev, dtype)
    v = astensor(frames, device=dev, dtype=dtype).permute(0, 3, 1, 2)
    if v.shape[-2:] != (224, 224):
        v = F.interpolate(v, size=(224, 224), mode="bilinear", align_corners=False)
    v = (v.flip(1) * 255).permute(1, 0, 2, 3)  # BGR, 0..255, (3, T, 224, 224)
    a = audio if isinstance(audio, torch.Tensor) else torch.as_tensor(np.asarray(audio))
    cc = mfcc(a, rate).T.to(dev, dtype)  # (13, frames)
    n = min(v.shape[1], len(a) // (rate // SYNCNET_FPS)) - 5
    if n <= 2 * vshift:
        raise ValueError(f"clip too short: {n} windows for a +-{vshift} frame search")
    im_feat, cc_feat = [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            idx = range(i, min(n, i + batch_size))
            im_feat.append(model.forward_lip(torch.stack([v[:, j:j + 5] for j in idx])))
            cc_feat.append(model.forward_aud(torch.stack([cc[None, :, 4 * j:4 * j + 20] for j in idx])))
    im, au = torch.cat(im_feat).cpu().double(), torch.cat(cc_feat).cpu().double()
    win = 2 * vshift + 1
    aup = F.pad(au, (0, 0, vshift, vshift))
    dists = torch.stack([F.pairwise_distance(im[i:i + 1].expand(win, -1), aup[i:i + win]) for i in range(len(im))])
    mdist = dists.mean(0)
    minval, minidx = mdist.min(0)
    return Sync(offset=int(vshift - minidx), confidence=float(mdist.median() - minval), distance=float(minval),
                frames=len(im))


def landmark_distance(pred, gt) -> torch.Tensor:
    """LMD: mean distance between corresponding (mouth) landmarks ``(..., K, D)``, per frame."""
    p, g = pair(pred, gt)
    return torch.linalg.vector_norm(p - g, dim=-1).mean(dim=-1)


def lip_errors(pred, gt, lip_vertices, *, squared: bool = True) -> torch.Tensor:
    """Per frame, the largest lip-vertex error: ``(..., T, V, 3) -> (..., T)``."""
    p, g = pair(pred, gt)
    idx = indices(lip_vertices, p.device)
    err = (p[..., idx, :] - g[..., idx, :]).pow(2).sum(-1)
    return (err if squared else err.sqrt()).amax(dim=-1)


def lip_vertex_error(pred, gt, lip_vertices, *, squared: bool = True) -> torch.Tensor:
    """LVE of sequences ``(..., T, V, 3)``: per frame the largest error over ``lip_vertices``, averaged over
    frames; one value per sequence.

    ``squared=True`` (default) is the squared L2 distance, as FaceFormer's and CodeTalker's evaluation code
    compute it; papers print it in their dataset's units squared (scaled, e.g. x 1e-5 on VOCASET).
    """
    return lip_errors(pred, gt, lip_vertices, squared=squared).mean(dim=-1)


def upper_face_dynamics(seq, template, upper_vertices) -> torch.Tensor:
    """CodeTalker's motion statistic: per upper-face vertex, the standard deviation over time of its squared
    displacement from ``template`` ``(V, 3)``, averaged over the vertices."""
    x = astensor(seq)
    t = astensor(template, device=x.device, dtype=x.dtype)
    idx = indices(upper_vertices, x.device)
    d = (x[..., idx, :] - t[idx]).pow(2).sum(-1)  # (..., T, V)
    return d.std(dim=-2, unbiased=False).mean(dim=-1)


def fdd(pred, gt, template, upper_vertices) -> torch.Tensor:
    """FDD of one sequence: ground-truth upper-face dynamics minus the prediction's (CodeTalker's sign)."""
    return upper_face_dynamics(gt, template, upper_vertices) - upper_face_dynamics(pred, template, upper_vertices)
