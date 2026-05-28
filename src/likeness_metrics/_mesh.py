"""Reading meshes and landmark files: Wavefront OBJ, MeshLab picked points (.pp), .npy and .txt points."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch


def read_obj(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Vertices ``(V, 3)`` float64 and triangles ``(F, 3)`` (polygons fanned into triangles; 0-based)."""
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "v":
                verts.append([float(x) for x in tok[1:4]])
            elif tok[0] == "f":
                idx = [int(t.split("/")[0]) for t in tok[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                faces += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    if not verts:
        raise ValueError(f"{path}: no vertices")
    return torch.tensor(verts, dtype=torch.float64), torch.tensor(faces, dtype=torch.long).reshape(-1, 3)


def read_points(path: str | Path) -> torch.Tensor:
    """Points ``(N, 3)`` from ``.npy``, ``.txt`` (whitespace-separated) or MeshLab ``.pp`` (in file order)."""
    p = Path(path)
    if p.suffix == ".pp":
        pts = [[float(e.get(k)) for k in ("x", "y", "z")] for e in ET.parse(p).getroot().iter("point")
               if e.get("active", "1") != "0"]  # MeshLab marks unplaced points inactive
        return torch.tensor(pts, dtype=torch.float64)
    if p.suffix == ".npy":
        return torch.from_numpy(np.load(p)).double().reshape(-1, 3)
    return torch.from_numpy(np.loadtxt(p)).double().reshape(-1, 3)

