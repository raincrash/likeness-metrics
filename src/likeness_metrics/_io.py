"""Reading images and landmark files for protocols."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    """Image files in ``folder``, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"not a folder: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_rgb(path: str | Path, background: float | tuple[float, float, float] = 0.0) -> torch.Tensor:
    """``(H, W, 3)`` float64 in [0, 1]. Images with alpha are composited over ``background`` (a grey or RGB)."""
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):  # 16-bit grey: scale by its own range, not clip to 8 bits
        a = np.asarray(im, dtype=np.float64) / 65535.0
        return torch.from_numpy(np.repeat(a[..., None], 3, axis=-1))
    if im.mode not in ("RGB", "RGBA"):
        has_alpha = "A" in im.getbands() or (im.mode == "P" and "transparency" in im.info)
        im = im.convert("RGBA" if has_alpha else "RGB")
    a = torch.from_numpy(np.asarray(im, dtype=np.float64) / 255.0)
    if a.shape[-1] == 4:
        bg = torch.as_tensor(background, dtype=torch.float64).expand(3)
        a = a[..., :3] * a[..., 3:] + bg * (1 - a[..., 3:])
    return a


def read_landmarks(path: str | Path) -> tuple[str, dict[str, torch.Tensor]]:
    """``{"scheme": "mediapipe" | "68", "frames": {"<image file name>": [[x, y], ...]}}``, x and y in pixels.
    Without ``scheme``, it is inferred from the landmark count (478 or 468: mediapipe, 68: 68)."""
    d = json.loads(Path(path).read_text())
    frames = {k: torch.tensor(v, dtype=torch.float64) for k, v in d["frames"].items()}
    scheme = d.get("scheme")
    if scheme is None:
        counts = {len(v) for v in frames.values()}
        scheme = {68: "68", 468: "mediapipe", 478: "mediapipe"}.get(counts.pop() if len(counts) == 1 else 0)
        if scheme is None:
            raise ValueError(f'{path}: add "scheme" ("mediapipe" or "68"); the landmark count does not say')
    return scheme, frames
