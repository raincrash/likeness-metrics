"""3D reconstruction protocols.

``scan-to-mesh-v1`` (NoW-style): one sample per scan::

    gt/<id>.obj              ground-truth scan (its vertices are the scan points), cropped to the evaluated region
    gt/<id>.pp | .npy | .txt the scan's landmarks (NoW ships 7 as MeshLab .pp files)
    pred/<id>.obj            the reconstructed mesh
    pred/<id>_landmarks.npy  the same landmarks on the reconstruction, in the same order

Each prediction is aligned to its scan by the landmarks (similarity), refined by point-to-plane ICP (scale
included, as NoW optimises it), and every scan point's distance to the aligned surface is measured. Per scan:
median, mean, std. Set level, as NoW's challenge reports: the same statistics over all scan points of all scans
pooled. Distances are in the scan's units times ``unit_scale`` (e.g. 1000 for scans in metres -> mm).

Agreement with the official NoW evaluation is not verified: NoW's data is gated, and its tool also crops scans
in its own way, so treat numbers as NoW-*style* until checked on the real benchmark.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import torch

from .. import geometry
from .._mesh import read_obj, read_points
from .._tensor import astensor
from ..protocol import Protocol


def _landmarks(folder: Path, stem: str) -> Path:
    for suffix in (".pp", ".npy", ".txt"):
        for name in (f"{stem}{suffix}", f"{stem}_landmarks{suffix}"):
            if (folder / name).exists():
                return folder / name
    raise FileNotFoundError(f"no landmarks for {stem} in {folder}")


class ScanToMesh(Protocol):
    name, version = "scan-to-mesh", 1
    inputs = ("pred", "gt")
    defaults: dict[str, Any] = {"unit_scale": 1.0, "icp_iterations": 30, "icp_scale": True, "trim": None}
    metrics = {"median": "lower", "mean": "lower", "std": "lower"}
    set_metrics = {"median_all": "lower", "mean_all": "lower", "std_all": "lower"}

    def samples(self, pred: str | Path, gt: str | Path) -> Iterator[tuple[str, dict]]:
        gt, pred = Path(gt), Path(pred)
        scans = sorted(gt.glob("*.obj"))
        if not scans:
            raise ValueError(f"no scans in {gt}")
        missing = [s.stem for s in scans if not (pred / f"{s.stem}.obj").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} reconstructions missing in {pred}, e.g. {missing[:3]}")

        def load(s: Path) -> dict:
            scan, _ = read_obj(s)
            mv, mf = read_obj(pred / f"{s.stem}.obj")
            return {"scan": scan, "scan_lm": read_points(_landmarks(gt, s.stem)), "verts": mv, "faces": mf,
                    "mesh_lm": read_points(_landmarks(pred, s.stem))}

        return ((s.stem, load(s)) for s in scans)

    def begin(self) -> None:
        self._all: list[torch.Tensor] = []

    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        dev = torch.device(self.device)
        on = lambda x: astensor(x, device=dev)  # noqa: E731 (float32 on MPS)
        e = geometry.scan_to_mesh(on(sample["scan"]), on(sample["verts"]), sample["faces"].to(dev),
                                  on(sample["scan_lm"]), on(sample["mesh_lm"]),
                                  icp_iterations=self.params["icp_iterations"], icp_scale=self.params["icp_scale"],
                                  trim=self.params["trim"])
        d = e.distances.cpu() * self.params["unit_scale"]
        self._all.append(d)
        return geometry.distance_stats(d)

    def score_set(self) -> dict[str, float]:
        return {f"{k}_all": v for k, v in geometry.distance_stats(torch.cat(self._all)).items()}
