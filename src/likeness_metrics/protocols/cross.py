"""Cross-reenactment: an avatar of one person driven by another person's video. No ground truth exists, so:

- identity (``csim``): each output frame against a photo of the avatar's person, ArcFace.
- control (``aed``, ``apd``, ``agd``): each output frame against the driving frame it was driven by, MediaPipe
  judge (``agd`` is the blendshape gaze proxy, see ``control``).
- realism (``fid``, ``kid``, ``cmmd``, set-level): all outputs against a set of real images, when one is given.
- ``face_rate`` (set-level): the share of outputs in which the judge finds a face at all. Frames without a face
  are left out of the per-frame scores, so a method that breaks the face can't hide it: read both.

Inputs: ``--renders DIR`` (outputs, named like the driving frames), ``--driver DIR``, ``--source IMAGE``
and optionally ``--real DIR``. For several source/driver pairs in one report, make ``--source`` a folder of
``<pair>.png`` and put each pair's frames in ``renders/<pair>/`` and ``driver/<pair>/``; sample ids become
``<pair>/<frame>`` and the realism metrics pool every pair's outputs.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from .. import control, identity, realism
from .._io import list_images, read_rgb
from .._tensor import astensor
from ..protocol import Protocol


class CrossReenact(Protocol):
    name, version = "cross-reenact", 1
    inputs = ("renders", "driver", "source", "real")
    defaults: dict[str, Any] = {
        "background": 0.0,
        "kid_subset_size": 1000,
        "kid_subsets": 100,
        "inception_resize": "pytorch-fid",
    }
    metrics = {"csim": "higher", "aed": "lower", "apd": "lower", "agd": "lower"}

    def __init__(self, device: str | None = None, **params: Any):
        super().__init__(device, **params)
        self.set_metrics = {"face_rate": "higher"}
        self._real: list[Path] = []

    def samples(self, renders: str | Path, driver: str | Path, source: str | Path,
                real: str | Path | None = None) -> Iterator[tuple[str, dict]]:
        bg = self.params["background"]
        self.set_metrics = {"face_rate": "higher"}  # rebuilt each call: no carry-over between runs
        if Path(source).is_dir():  # several pairs: renders/<pair>/, driver/<pair>/, source/<pair>.<ext>
            srcs = {p.stem: p for p in list_images(source)}
            pairs = sorted(p.name for p in Path(renders).iterdir() if p.is_dir())
            lacking = [p for p in pairs if p not in srcs or not (Path(driver) / p).is_dir()]
            if not pairs or lacking:
                raise FileNotFoundError(f"each pair needs renders/<pair>/, driver/<pair>/ and source/<pair>.png; "
                                        f"incomplete: {lacking[:3] or 'no pair folders'}")
            jobs = [(f"{p}/", Path(renders) / p, Path(driver) / p, p) for p in pairs]
            self._sources = {p: read_rgb(srcs[p], bg) for p in pairs}
        else:
            jobs = [("", Path(renders), Path(driver), "")]
            self._sources = {"": read_rgb(source, bg)}
        frames = []
        for prefix, ren, drv, key in jobs:
            listed = list_images(drv)
            if not listed:
                raise ValueError(f"no driving frames in {drv}")
            missing = [f.name for f in listed if not (ren / f.name).exists()]
            if missing:
                raise FileNotFoundError(f"{len(missing)} of {len(listed)} renders missing in {ren}, "
                                        f"e.g. {missing[:3]}")
            frames += [(prefix + f.name, ren / f.name, f, key) for f in listed]
        self._real = list_images(real) if real else []
        if real and not self._real:
            raise ValueError(f"no real images in {real}")
        if self._real:
            self.set_metrics = {"face_rate": "higher", "fid": "lower", "kid": "lower", "cmmd": "lower"}
        # read eagerly above, stream frames below: begin() needs the source before the first frame
        return ((sid, {"render": read_rgb(r, bg), "driver": read_rgb(d, bg), "pair": key})
                for sid, r, d, key in frames)

    def begin(self) -> None:
        from ..judges.mediapipe import Tracker  # noqa: PLC0415

        self._tracker = Tracker()
        self._count, self._found = 0, 0
        self._inception: list[torch.Tensor] = []
        self._clip: list[torch.Tensor] = []
        self._pending: list[torch.Tensor] = []  # renders waiting for batched feature extraction
        self._source_emb = {}
        for key, image in self._sources.items():
            face = control.read([image], self._tracker)[0]
            if face is None:
                raise ValueError(f"no face found in the source image{f' of pair {key}' if key else ''}")
            self._source_emb[key] = self._embed(image, face)

    def _embed(self, image: torch.Tensor, face) -> torch.Tensor:
        from ..judges.arcface import MEDIAPIPE_FIVE  # noqa: PLC0415

        dev = torch.device(self.device)
        x = astensor(image, device=dev)
        return identity.embed(x, face.landmarks[MEDIAPIPE_FIVE, :2][None])[0]

    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        self._count += 1
        if self._real:  # features in batches of 16, so renders needn't stay in memory until score_set
            self._pending.append(sample["render"])
            if len(self._pending) == 16:
                self._flush()
        out_face, drv_face = control.read([sample["render"], sample["driver"]], self._tracker)
        if out_face is None:
            return {"csim": None, "aed": None, "apd": None, "agd": None}
        self._found += 1
        emb = self._embed(sample["render"], out_face)
        scores: dict[str, float | None] = {"csim": identity.csim(emb, self._source_emb[sample["pair"]]).item()}
        if drv_face is None:
            return scores | {"aed": None, "apd": None, "agd": None}
        return scores | control.compare_faces(out_face, drv_face, landmarks=False)

    def _flush(self) -> None:
        if self._pending:
            dev, resize = self.device, self.params["inception_resize"]
            self._inception.append(realism.features(self._pending, "inception", device=dev, resize=resize))
            self._clip.append(realism.features(self._pending, "clip", device=dev))
            self._pending = []

    def end(self) -> None:
        if getattr(self, "_tracker", None) is not None:
            self._tracker.close()
            self._tracker = None

    def score_set(self) -> dict[str, float]:
        out = {"face_rate": self._found / max(self._count, 1)}
        if self._real:
            bg, dev = self.params["background"], self.device

            def real():
                return (read_rgb(p, bg) for p in self._real)

            self._flush()
            fi, fc = torch.cat(self._inception), torch.cat(self._clip)
            ri = realism.features(real(), "inception", device=dev, resize=self.params["inception_resize"])
            out["fid"] = realism.frechet_distance(fi, ri).item()
            out["kid"] = realism.kernel_inception_distance(
                fi, ri, subsets=self.params["kid_subsets"], subset_size=self.params["kid_subset_size"]).item()
            out["cmmd"] = realism.cmmd(fc, realism.features(real(), "clip", device=dev)).item()
        return out
