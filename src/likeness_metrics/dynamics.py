"""Motion dynamics: how fast and how smoothly the head, lips, eyebrows and hands move, from 2D landmarks.

A talking or gesturing avatar can be accurate frame by frame and still move wrongly: a frozen head, mumbling
lips, eyebrows that never lift, hands that jerk. These statistics describe the motion itself, so an output is
compared with the real video (or the driver, or real footage of the person) by how close its numbers are.
There is no single reference implementation; the definitions are:

For a landmark track ``x_t`` ``(T, K, 2)`` in pixels at ``fps`` frames per second, normalised by a per-frame
``scale`` ``s_t`` (the face's outer-eye-corner distance, or the hand's palm length):

- velocity ``v_t = (x_{t+1} - x_t) * fps / s_t``, speed = ``|v_t|`` averaged over the K points;
- acceleration ``a_t = (x_{t+1} - 2 x_t + x_{t-1}) * fps^2 / s_t``, magnitude averaged over the K points;
- each reported as the mean and standard deviation over frames (``MotionStats``), in scales per second
  and scales per second squared. A frame difference counts only if every frame it uses has the landmarks
  (missing detections are NaN), and the scale is the mean of those frames'.

Groups (MediaPipe's 478 landmarks, or ``scheme="68"``):

- **head**: the rigid points (eye corners, nose bridge and tip, forehead), as they move in the image;
- **lips** and **brows**: their points after removing head motion: every frame is fitted onto the first
  frame by a similarity on the rigid points, and the fit applied to the whole face (``stabilise``);
- **hands**: MediaPipe Hand Landmarker's 21 points per hand, scale = wrist to middle-finger knuckle (0 to 9).

Two more descriptions of natural motion:

- **blinks** (``blinks``): the eye aspect ratio (Soukupová and Čech 2016) per frame, ``EAR = (|p2 - p6| +
  |p3 - p5|) / (2 |p1 - p4|)`` averaged over both eyes; a frame is closed when its EAR is below ``ratio``
  (0.6) times the video's open-eye level (its 90th percentile), and a blink is a run of closed frames at most
  1 s long. Reported as blinks per minute and mean blink duration. People blink roughly 10-20 times a minute
  when talking; avatars often never do, or blink mechanically.
- **head-pose diversity** (``pose_diversity``): the standard deviation over time of yaw, pitch and roll in
  degrees (SadTalker's "Diversity" measures the same spread, with a different head-pose network).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ._tensor import astensor
from .regions import MEDIAPIPE, OUTER_EYE_CORNERS

#: Points that move with the skull, not with expression: eye corners, nose bridge and tip, forehead.
RIGID = {
    "mediapipe": [33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 10, 151, 9, 8],
    "68": [27, 28, 29, 30, 31, 33, 35, 36, 39, 42, 45],
}
LIPS = {"mediapipe": MEDIAPIPE["mouth"] + MEDIAPIPE["mouth_interior"], "68": list(range(48, 68))}
BROWS = {
    "mediapipe": [46, 53, 52, 65, 55, 70, 63, 105, 66, 107, 276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
    "68": list(range(17, 27)),
}
#: MediaPipe hand landmarks: wrist and middle-finger MCP, whose distance is the hand's scale.
PALM = (0, 9)


@dataclass(frozen=True)
class MotionStats:
    """Speed and acceleration magnitude of a landmark group, mean and std over frames, in scales per second
    (squared for acceleration). ``frames``: how many velocity samples were valid."""

    speed_mean: float
    speed_std: float
    accel_mean: float
    accel_std: float
    frames: int

    def to_dict(self) -> dict:
        return asdict(self)


def _track(seq) -> torch.Tensor:
    x = astensor(seq)
    if x.ndim != 3 or x.shape[-1] < 2:
        raise ValueError(f"need a landmark track (T, K, 2), got {tuple(x.shape)}")
    return x[..., :2]


def motion(seq, fps: float, scale=None) -> MotionStats:
    """``MotionStats`` of a landmark track ``(T, K, 2)``: frames with any NaN are missing. ``scale``: a number or
    per-frame ``(T,)`` (default 1, so pixels). Needs 3 consecutive valid frames for acceleration."""
    x = _track(seq)
    t = x.shape[0]
    s = torch.ones(t, dtype=x.dtype, device=x.device) if scale is None else (
        astensor(scale, device=x.device, dtype=x.dtype).expand(t))
    ok = torch.isfinite(x).all(dim=(-2, -1)) & torch.isfinite(s) & (s > 0)
    v_ok = ok[1:] & ok[:-1]
    a_ok = ok[2:] & ok[1:-1] & ok[:-2]
    if not v_ok.any():
        raise ValueError("no two consecutive frames with landmarks")
    v = (x[1:] - x[:-1]) * fps / ((s[1:] + s[:-1]) / 2)[:, None, None]
    speed = torch.linalg.vector_norm(v, dim=-1).mean(-1)[v_ok]
    if a_ok.any():
        a = (x[2:] - 2 * x[1:-1] + x[:-2]) * fps**2 / ((s[2:] + s[1:-1] + s[:-2]) / 3)[:, None, None]
        acc = torch.linalg.vector_norm(a, dim=-1).mean(-1)[a_ok]
        am, asd = acc.mean().item(), (acc.std().item() if acc.numel() > 1 else 0.0)
    else:
        am = asd = float("nan")
    return MotionStats(speed.mean().item(), speed.std().item() if speed.numel() > 1 else 0.0, am, asd,
                       int(v_ok.sum()))


def face_scale(seq, scheme: str = "mediapipe") -> torch.Tensor:
    """Per-frame outer-eye-corner distance ``(T,)`` of a face track ``(T, K, 2)``."""
    x = _track(seq)
    left, right = OUTER_EYE_CORNERS[scheme]
    return torch.linalg.vector_norm(x[:, right] - x[:, left], dim=-1)


def stabilise(seq, scheme: str = "mediapipe") -> torch.Tensor:
    """The face track with head motion removed: each frame mapped onto the first valid frame by the least-squares
    similarity of their ``RIGID`` points. Missing frames stay NaN."""
    from .geometry import umeyama  # noqa: PLC0415

    x = _track(seq)
    ok = torch.isfinite(x).all(dim=(-2, -1))
    if not ok.any():
        raise ValueError("no frame with landmarks")
    rigid = RIGID[scheme]
    ref = x[int(ok.nonzero()[0])][rigid]
    out = torch.full_like(x, float("nan"))
    fit = umeyama(x[ok][:, rigid], ref.expand(int(ok.sum()), *ref.shape))
    out[ok] = fit.apply(x[ok])
    return out


def head(seq, fps: float, scheme: str = "mediapipe") -> MotionStats:
    """Head motion: the rigid points' speed and acceleration in the image, in eye-corner distances."""
    x = _track(seq)
    return motion(x[:, RIGID[scheme]], fps, face_scale(x, scheme))


def lips(seq, fps: float, scheme: str = "mediapipe") -> MotionStats:
    """Lip motion relative to the head (``stabilise``), in the first frame's eye-corner distances."""
    s = stabilise(seq, scheme)
    return motion(s[:, LIPS[scheme]], fps, face_scale(s, scheme))


def brows(seq, fps: float, scheme: str = "mediapipe") -> MotionStats:
    """Eyebrow motion relative to the head (``stabilise``), in the first frame's eye-corner distances."""
    s = stabilise(seq, scheme)
    return motion(s[:, BROWS[scheme]], fps, face_scale(s, scheme))


def hand(seq, fps: float) -> MotionStats:
    """One hand's motion from MediaPipe hand landmarks ``(T, 21, 2)`` (NaN where it isn't detected), in palm
    lengths (wrist to middle-finger knuckle)."""
    x = _track(seq)
    return motion(x, fps, torch.linalg.vector_norm(x[:, PALM[1]] - x[:, PALM[0]], dim=-1))


def hand_tracks(frames: list) -> dict[str, torch.Tensor]:
    """Per-frame ``HandTracker`` results -> one track ``(T, 21, 2)`` per handedness label, NaN where that hand
    is missing. MediaPipe's labels assume a mirrored image; they only need to be consistent within a video."""
    t = len(frames)
    tracks: dict[str, torch.Tensor] = {}
    for i, hands in enumerate(frames):
        for h in hands:
            tr = tracks.setdefault(h.handedness, torch.full((t, 21, 2), float("nan"), dtype=torch.float64))
            if torch.isnan(tr[i]).all():  # the most confident hand per label wins
                tr[i] = h.landmarks[:, :2].to(tr)
    return tracks


def summary(face_seq=None, fps: float = 25.0, *, hands: dict | None = None,
            scheme: str = "mediapipe") -> dict[str, dict]:
    """Every group's ``MotionStats`` as dicts: ``head``, ``lips``, ``brows`` from a face track, and
    ``hand_<label>`` per hand track (``hand_tracks``)."""
    out = {}
    if face_seq is not None:
        out |= {name: fn(face_seq, fps, scheme).to_dict() for name, fn in (("head", head), ("lips", lips),
                                                                            ("brows", brows))}
    for label, tr in (hands or {}).items():
        out[f"hand_{label.lower()}"] = hand(tr, fps).to_dict()
    return out


#: Eye-aspect-ratio points per eye (p1 .. p6: outer corner, two upper lid points, inner corner, two lower lid
#: points, matching the 68-point order).
EYES = {
    "mediapipe": ([33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]),
    "68": ([36, 37, 38, 39, 40, 41], [42, 43, 44, 45, 46, 47]),
}


@dataclass(frozen=True)
class BlinkStats:
    """``rate``: blinks per minute; ``duration``: mean blink length in seconds (NaN without blinks);
    ``blinks``: how many; ``open_ear``: the open-eye EAR level the threshold was set from."""

    rate: float
    duration: float
    blinks: int
    open_ear: float

    def to_dict(self) -> dict:
        return asdict(self)


def eye_aspect_ratio(seq, scheme: str = "mediapipe") -> torch.Tensor:
    """EAR per frame ``(T,)``, the mean of both eyes, from landmarks ``(T, K, 2|3)``; NaN where missing.

    Pass 3D landmarks when you have them (MediaPipe's z is scaled like x): in 2D, a turned head foreshortens the
    eye's width and the ratio balloons (to 4x on INSTA's head turns), which hides blinks; in 3D it holds steady.
    """
    x = astensor(seq)
    if x.ndim != 3 or x.shape[-1] not in (2, 3):
        raise ValueError(f"need a landmark track (T, K, 2|3), got {tuple(x.shape)}")

    def ear(idx: list[int]) -> torch.Tensor:
        p = x[:, idx]
        dist = lambda a, b: torch.linalg.vector_norm(p[:, a] - p[:, b], dim=-1)  # noqa: E731
        return (dist(1, 5) + dist(2, 4)) / (2 * dist(0, 3))

    left, right = EYES[scheme]
    return (ear(left) + ear(right)) / 2


def blinks(seq, fps: float, scheme: str = "mediapipe", *, ratio: float = 0.6,
           max_duration: float = 1.0) -> BlinkStats:
    """Blink rate and duration from a face track ``(T, K, 2|3)`` (or an EAR series ``(T,)``) at ``fps``.

    A blink is a run of frames, at most ``max_duration`` long, whose EAR falls below ``ratio`` times the open-eye
    level (the 90th percentile of the clip). Give 3D landmarks for footage with head turns (``eye_aspect_ratio``).
    """
    x = astensor(seq)
    ear = x if x.ndim == 1 else eye_aspect_ratio(x, scheme)
    ok = torch.isfinite(ear)
    if ok.sum() < 2:
        raise ValueError("need at least two frames with eyes")
    level = torch.quantile(ear[ok], 0.9).item()
    closed = (ear < ratio * level) & ok
    runs, start = [], None
    for t, c in enumerate(closed.tolist() + [False]):
        if c and start is None:
            start = t
        elif not c and start is not None:
            runs.append(t - start)
            start = None
    runs = [r for r in runs if r / fps <= max_duration]
    minutes = int(ok.sum()) / fps / 60
    return BlinkStats(len(runs) / minutes, sum(runs) / len(runs) / fps if runs else float("nan"), len(runs), level)


def euler_angles(rotations) -> torch.Tensor:
    """Yaw, pitch, roll in degrees ``(..., 3)`` of rotation matrices ``(..., 3, 3)``, for ``R = Rz(roll)
    Ry(yaw) Rx(pitch)``."""
    r = astensor(rotations)
    pitch = torch.atan2(r[..., 2, 1], r[..., 2, 2])
    yaw = torch.asin((-r[..., 2, 0]).clamp(-1, 1))
    roll = torch.atan2(r[..., 1, 0], r[..., 0, 0])
    return torch.rad2deg(torch.stack([yaw, pitch, roll], dim=-1))


def pose_diversity(rotations) -> dict[str, float]:
    """Standard deviation over time of yaw, pitch and roll (degrees) of head rotations ``(T, 3, 3)`` (e.g.
    ``judges.mediapipe.Face.rotation``), and their mean as ``"mean"``. Frames with NaN are skipped."""
    a = euler_angles(rotations)
    a = a[torch.isfinite(a).all(-1)]
    if len(a) < 2:
        raise ValueError("need at least two head rotations")
    sd = a.std(dim=0)
    return {"yaw": sd[0].item(), "pitch": sd[1].item(), "roll": sd[2].item(), "mean": sd.mean().item()}
