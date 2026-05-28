"""Self-reenactment and novel-view protocols: an avatar's renders against held-out real frames.

Both protocols score PSNR, SSIM and LPIPS on the full frame; with ``control`` true also AKD, AED, APD and AGD
against the ground-truth frame (MediaPipe judge; frames where it finds no face are skipped); and, when 2D
landmarks of the ground-truth frames are given, the image metrics inside landmark regions (``psnr/face``,
``lpips/mouth_interior`` ...). Region masks come from the ground truth only, so every method is measured on
the same pixels. A region smaller than ``min_region_px``
in a frame (the mouth interior with the mouth closed) is skipped for that frame.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from .. import appearance, regions
from .._io import list_images, read_landmarks, read_rgb
from .._tensor import astensor
from ..protocol import Protocol

_DIRECTIONS = {"psnr": "higher", "ssim": "higher", "lpips": "lower"}


class PairedImages(Protocol):
    """Renders against ground-truth images with the same file names (``--renders DIR --gt DIR``)."""

    name, version = "paired-images", 1
    inputs = ("renders", "gt", "landmarks")
    defaults: dict[str, Any] = {
        "background": 0.0,  # grey level images with alpha are composited over
        "lpips_net": "alex",
        "regions": ["face", "mouth", "mouth_interior", "eyes"],
        "region_erode_px": 0,
        "min_region_px": 16,
        "psnr_max_db": 100.0,  # an exact copy scores this instead of infinity, so means stay finite
        "control": False,  # also AKD, AED, APD, AGD of each render against its ground-truth frame (MediaPipe)
    }

    def __init__(self, device: str | None = None, *, with_regions: bool = False, **params: Any):
        super().__init__(device, **params)
        self.with_regions = with_regions
        names = [""] + ([f"/{r}" for r in self.params["regions"]] if with_regions else [])
        self.metrics = {f"{m}{r}": d for r in names for m, d in _DIRECTIONS.items()}
        if self.params["control"]:
            self.metrics |= {"akd": "lower", "aed": "lower", "apd": "lower", "agd": "lower"}

    def begin(self) -> None:
        if self.params["control"]:
            from ..judges.mediapipe import Tracker  # noqa: PLC0415

            self._tracker = Tracker()

    def end(self) -> None:
        if getattr(self, "_tracker", None) is not None:
            self._tracker.close()
            self._tracker = None

    def _frames(self, gt: str | Path) -> list[Path]:
        return list_images(gt)

    def samples(self, renders: str | Path, gt: str | Path, landmarks: str | Path | None = None,
                ) -> Iterator[tuple[str, dict]]:
        frames = self._frames(gt)
        if not frames:
            raise ValueError(f"no ground-truth images in {gt}")
        missing = [f.name for f in frames if not (Path(renders) / f.name).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(frames)} renders missing in {renders}, "
                                    f"e.g. {missing[:3]}")
        scheme, marks = read_landmarks(landmarks) if landmarks else ("mediapipe", {})
        if self.with_regions:
            lacking = [f.name for f in frames if f.name not in marks]
            if lacking:
                raise ValueError(f"no landmarks for {len(lacking)} frames, e.g. {lacking[:3]}")
        bg = self.params["background"]
        for f in frames:
            sample = {"render": read_rgb(Path(renders) / f.name, bg), "image": read_rgb(f, bg)}
            if self.with_regions:
                sample["landmarks"], sample["scheme"] = marks[f.name], scheme
            yield f.name, sample

    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        dev = torch.device(self.device)
        pred, gt = astensor(sample["render"], device=dev), astensor(sample["image"], device=dev)
        masks: dict[str, torch.Tensor | None] = {"": None}
        if self.with_regions:
            h, w = gt.shape[:2]
            found = regions.from_landmarks(sample["landmarks"], h, w, sample["scheme"],
                                           tuple(self.params["regions"]), pixels=-self.params["region_erode_px"])
            masks |= {f"/{k}": v.to(dev) for k, v in found.items()}
        out: dict[str, float | None] = {}
        for suffix, m in masks.items():
            if m is not None and int(m.sum()) < self.params["min_region_px"]:
                out |= {f"{k}{suffix}": None for k in _DIRECTIONS}
                continue
            out[f"psnr{suffix}"] = appearance.psnr(pred, gt, m, max_db=self.params["psnr_max_db"]).item()
            out[f"ssim{suffix}"] = appearance.ssim(pred, gt, m).item()
            out[f"lpips{suffix}"] = appearance.lpips(pred, gt, m, net=self.params["lpips_net"]).item()
        if self.params["control"]:
            from .. import control  # noqa: PLC0415

            faces = control.read([sample["render"], sample["image"]], self._tracker)
            if None in faces:
                out |= {"akd": None, "aed": None, "apd": None, "agd": None}
            else:
                out |= control.compare_faces(faces[0], faces[1])
        return out


class InstaHeldOut(PairedImages):
    """INSTA (Zielonka et al. 2023) held-out frames: the last ``test_frames`` of a subject's ``images/``.

    ``--data`` is a subject folder as INSTA distributes it (``images/*.png`` with alpha). Ground truth is
    composited over ``background``, as the renders should be; renders are named like the source frames.
    Agreement with numbers published by other papers is not verified yet: their background, crop and LPIPS
    backbone vary, which is why they are parameters here.
    """

    name, version = "insta-heldout", 1
    inputs = ("renders", "data", "landmarks")
    defaults = {**PairedImages.defaults, "test_frames": 350, "lpips_net": "vgg"}

    def _frames(self, data: str | Path) -> list[Path]:
        frames = list_images(Path(data) / "images")
        n = self.params["test_frames"]
        if len(frames) <= n:
            raise ValueError(f"{data} has {len(frames)} frames, not more than the {n} held out")
        return frames[-n:]

    def samples(self, renders: str | Path, data: str | Path, landmarks: str | Path | None = None,
                ) -> Iterator[tuple[str, dict]]:
        return super().samples(renders, data, landmarks)
