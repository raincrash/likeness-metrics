"""Talking-avatar protocols: lip sync and motion for video, LVE and FDD for 3D meshes.

``talking-video-v1``, one sample per clip::

    renders/<clip>/*.png   the avatar's frames, 25 fps
    audio/<clip>.wav       16 kHz speech the clip should match
    gt/<clip>/*.png        optional: the real video, same frame names

Scores per clip: LSE-D, LSE-C and the absolute AV offset (SyncNet, on face crops cut like syncnet_python's
pipeline unless ``crop`` is ``"none"``), flicker (motion from the ground truth when given). With ground
truth also LMD (MediaPipe lip landmarks) and tLP. Set-level with ground truth: FVD over non-overlapping
16-frame clips.

``speech-3d-v1``, one sample per sequence: ``pred/<seq>.npy`` and ``gt/<seq>.npy`` vertex sequences
``(T, V, 3)``, plus ``--lip-vertices`` and ``--upper-vertices`` index files (``.npy`` or whitespace-separated
text) for the mesh topology, and optionally ``--templates`` (a ``<seq>.npy`` folder or one ``.npy``; default:
each ground-truth sequence's first frame). Scores LVE and FDD (CodeTalker definitions). Region indices are
inputs because they come with each dataset's licence (FLAME's, for VOCASET and BIWI fits).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import speech, temporal
from .._io import list_images, read_rgb
from .._tensor import astensor
from ..protocol import Protocol
from ..regions import SCHEMES

# MediaPipe lip landmarks for LMD: the outer and inner lip contours.
_LIPS = sorted(set(SCHEMES["mediapipe"]["mouth"]) | set(SCHEMES["mediapipe"]["mouth_interior"]))


def _clips(folder: Path) -> list[Path]:
    clips = sorted(p for p in folder.iterdir() if p.is_dir())
    if not clips:
        raise ValueError(f"no clip folders in {folder}")
    return clips


def _video(folder: Path, bg: float) -> torch.Tensor:
    frames = list_images(folder)
    if not frames:
        raise ValueError(f"no frames in {folder}")
    return torch.stack([read_rgb(f, bg) for f in frames])


class TalkingVideo(Protocol):
    name, version = "talking-video", 1
    inputs = ("renders", "audio", "gt")
    defaults: dict[str, Any] = {
        "background": 0.0,
        "crop": "mediapipe",  # or "none" when renders are already 224 x 224 face crops
        "vshift": 15,
        "lpips_net": "alex",
        "fvd_frames": 16,
    }

    def __init__(self, device: str | None = None, **params: Any):
        super().__init__(device, **params)
        if self.params["crop"] not in ("mediapipe", "none"):
            raise ValueError("crop must be 'mediapipe' or 'none'")
        self.metrics = {"lse_d": "lower", "lse_c": "higher", "av_offset": "lower", "flicker": "lower"}
        self._gt: Path | None = None

    def samples(self, renders: str | Path, audio: str | Path, gt: str | Path | None = None,
                ) -> Iterator[tuple[str, dict]]:
        clips = _clips(Path(renders))
        audio_clips = {p.stem for p in Path(audio).glob("*.wav")}
        missing = sorted(audio_clips - {c.name for c in clips})
        if missing:  # every clip with audio must have been rendered
            raise FileNotFoundError(f"no renders for {len(missing)} clips with audio, e.g. {missing[:3]}")
        missing = [c.name for c in clips if c.name not in audio_clips]
        if missing:
            raise FileNotFoundError(f"no audio for {len(missing)} clips, e.g. {missing[:3]}")
        self._gt = Path(gt) if gt else None
        # rebuilt each call, so a run without ground truth after one with it doesn't keep its metrics
        self.metrics = {"lse_d": "lower", "lse_c": "higher", "av_offset": "lower", "flicker": "lower"}
        self.set_metrics = {}
        if self._gt:
            gt_clips = {p.name for p in self._gt.iterdir() if p.is_dir()}
            mismatch = sorted(gt_clips ^ {c.name for c in clips})
            if mismatch:
                raise FileNotFoundError(f"renders and ground truth differ in clips, e.g. {mismatch[:3]}")
            for c in clips:  # frames pair by name; the extension may differ (.png renders, .jpg ground truth)
                names = [f.stem for f in list_images(c)]
                if names != [f.stem for f in list_images(self._gt / c.name)]:
                    raise FileNotFoundError(f"{c.name}: render and ground-truth frame names differ")
            self.metrics |= {"lmd": "lower", "tlp": "lower"}
            self.set_metrics = {"fvd": "lower"}
        bg = self.params["background"]

        def load(c: Path) -> dict:
            s = {"render": _video(c, bg), "audio": speech.read_wav(Path(audio) / f"{c.name}.wav")}
            if self._gt:
                s["gt"] = _video(self._gt / c.name, bg)
                if s["gt"].shape != s["render"].shape:
                    raise ValueError(f"{c.name}: render and ground truth differ in shape or frame count")
            return s

        return ((c.name, load(c)) for c in clips)

    def begin(self) -> None:
        from ..judges.mediapipe import Tracker  # noqa: PLC0415

        self._tracker = Tracker()
        self._fvd: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])

    def _fvd_clips(self, video: torch.Tensor) -> list[torch.Tensor]:
        n = self.params["fvd_frames"]
        return [video[i:i + n] for i in range(0, video.shape[0] - n + 1, n)]

    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        dev = self.device
        video, (audio, rate) = sample["render"], sample["audio"]
        faces = speech.crop_faces(video, self._tracker) if self.params["crop"] == "mediapipe" else video
        s = speech.sync(faces, audio, rate, vshift=self.params["vshift"], device=dev)
        out: dict[str, float | None] = {"lse_d": s.distance, "lse_c": s.confidence, "av_offset": abs(s.offset),
                                        "flicker": temporal.flicker(video, sample.get("gt"), device=dev).item()}
        if "gt" in sample:
            gt = sample["gt"]
            from ..control import read  # noqa: PLC0415

            pairs = [(p, g) for p, g in zip(read(list(video), self._tracker), read(list(gt), self._tracker),
                                            strict=True) if p is not None and g is not None]
            out["lmd"] = (sum(speech.landmark_distance(p.landmarks[_LIPS, :2], g.landmarks[_LIPS, :2]).item()
                              for p, g in pairs) / len(pairs)) if pairs else None
            pd, gd = astensor(video, device=dev), astensor(gt, device=dev)
            out["tlp"] = temporal.tlp(pd, gd, net=self.params["lpips_net"]).item()
            for clip in self._fvd_clips(video):
                self._fvd[0].append(temporal.fvd_features([clip], device=dev))
            for clip in self._fvd_clips(gt):
                self._fvd[1].append(temporal.fvd_features([clip], device=dev))
        return out

    def end(self) -> None:
        if getattr(self, "_tracker", None) is not None:
            self._tracker.close()
            self._tracker = None

    def score_set(self) -> dict[str, float]:
        if not self._gt:
            return {}
        fake, real = self._fvd
        if len(fake) < 2:  # too few clips for a covariance: leave FVD out rather than lose the per-clip scores
            self.notes.append(f"fvd left out: needs at least two {self.params['fvd_frames']}-frame clips, "
                              f"got {len(fake)}")
            return {}
        return {"fvd": temporal.fvd(torch.cat(fake), torch.cat(real)).item()}


def _indices(path: str | Path) -> np.ndarray:
    p = Path(path)
    return np.load(p).astype(np.int64).ravel() if p.suffix == ".npy" else np.loadtxt(p, dtype=np.int64).ravel()


class Speech3D(Protocol):
    name, version = "speech-3d", 1
    inputs = ("pred", "gt", "lip_vertices", "upper_vertices", "templates")
    defaults: dict[str, Any] = {"lve_squared": True}
    metrics = {"lve": "lower", "fdd": "lower"}
    #: ``lve_frames``: LVE averaged over all frames of all sequences, as CodeTalker's script reports it
    #: (``lve``'s summary averages per sequence first, so long sequences weigh the same as short ones).
    set_metrics = {"lve_frames": "lower"}

    def begin(self) -> None:
        self._frame_err: list[torch.Tensor] = []

    def samples(self, pred: str | Path, gt: str | Path, lip_vertices: str | Path, upper_vertices: str | Path,
                templates: str | Path | None = None) -> Iterator[tuple[str, dict]]:
        seqs = sorted(Path(gt).glob("*.npy"))
        if not seqs:
            raise ValueError(f"no .npy sequences in {gt}")
        missing = [s.name for s in seqs if not (Path(pred) / s.name).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} predictions missing, e.g. {missing[:3]}")
        lips, upper = _indices(lip_vertices), _indices(upper_vertices)
        tdir = Path(templates) if templates else None

        def load(s: Path) -> dict:
            g, p = torch.from_numpy(np.load(s)).double(), torch.from_numpy(np.load(Path(pred) / s.name)).double()
            if p.shape != g.shape:
                raise ValueError(f"{s.name}: prediction {tuple(p.shape)} vs ground truth {tuple(g.shape)}")
            if tdir is None:
                t = g[0]
            else:
                t = torch.from_numpy(np.load(tdir / s.name if tdir.is_dir() else tdir)).double().reshape(-1, 3)
            return {"pred": p, "gt": g, "template": t, "lips": lips, "upper": upper}

        return ((s.stem, load(s)) for s in seqs)

    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        p, g = sample["pred"], sample["gt"]
        per_frame = speech.lip_errors(p, g, sample["lips"], squared=self.params["lve_squared"])
        self._frame_err.append(per_frame)
        return {"lve": per_frame.mean().item(),
                "fdd": speech.fdd(p, g, sample["template"], sample["upper"]).item()}

    def score_set(self) -> dict[str, float]:
        return {"lve_frames": torch.cat(self._frame_err).mean().item()}
