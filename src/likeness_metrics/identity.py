"""Identity: does the avatar still look like the person?

All scores are cosine similarities of ArcFace embeddings (higher is more alike, 1 is identical):

- ``csim``: output vs a reference photo of the person (CSIM in avatar papers).
- ``drift``: each frame of a sequence vs its first frame, so identity loss over time shows up.
- ``cross_view``: mean similarity between renders of one moment from different views.

The pure functions take embeddings; ``embed`` makes them from images, finding the five alignment keypoints with
the MediaPipe judge unless you pass them. ArcFace weights are for non-commercial research (see WEIGHTS.md).
"""

from __future__ import annotations

import torch

from ._tensor import astensor


def cosine(a, b) -> torch.Tensor:
    """Cosine similarity of embeddings ``(..., D)``, broadcast: many frames ``(N, D)`` against one reference
    ``(D,)`` or ``(1, D)`` gives ``(N,)``."""
    p = astensor(a)
    g = astensor(b, device=p.device, dtype=p.dtype)
    return torch.nn.functional.cosine_similarity(p, g, dim=-1)


def csim(output_embeddings, reference_embeddings) -> torch.Tensor:
    """CSIM: cosine similarity between the avatar's and the reference person's embeddings ``(..., D)``."""
    return cosine(output_embeddings, reference_embeddings)


def drift(embeddings) -> torch.Tensor:
    """Similarity of every frame to the first, ``(..., T, D) -> (..., T)``; frame 0 scores 1."""
    e = astensor(embeddings)
    return cosine(e, e[..., :1, :].expand_as(e))


def cross_view(embeddings) -> torch.Tensor:
    """Mean similarity over all pairs of views, ``(..., V, D) -> (...)``. Needs at least two views."""
    e = astensor(embeddings)
    v = e.shape[-2]
    if v < 2:
        raise ValueError("cross-view identity needs at least two views")
    e = e / torch.linalg.vector_norm(e, dim=-1, keepdim=True)
    sim = e @ e.mT
    return (sim.sum(dim=(-2, -1)) - sim.diagonal(dim1=-2, dim2=-1).sum(-1)) / (v * (v - 1))


def keypoints(images, tracker=None) -> list[torch.Tensor | None]:
    """ArcFace's five alignment keypoints ``(5, 2)`` per image from the MediaPipe judge (``None``: no face)."""
    from .control import read  # noqa: PLC0415
    from .judges.arcface import MEDIAPIPE_FIVE  # noqa: PLC0415

    return [None if f is None else f.landmarks[MEDIAPIPE_FIVE, :2] for f in read(images, tracker)]


def embed(images, keypoints_5=None, tracker=None) -> torch.Tensor:
    """Unit ArcFace embeddings ``(N, 512)`` of images ``(N, H, W, 3)`` in [0, 1].

    ``keypoints_5``: ``(N, 5, 2)`` pixels (eye centres, nose tip, mouth corners, image-left first). When
    omitted they come from the MediaPipe judge, and an image without a face raises.
    """
    from .judges.arcface import align, embed_crops  # noqa: PLC0415

    x = astensor(images)
    if x.ndim == 3:
        x = x[None]
    if keypoints_5 is None:
        found = keypoints(list(x), tracker)
        missing = [i for i, k in enumerate(found) if k is None]
        if missing:
            raise ValueError(f"no face found in images {missing}")
        keypoints_5 = torch.stack(found)
    k = astensor(keypoints_5, device=x.device, dtype=x.dtype)
    return embed_crops(align(x, k.reshape(-1, 5, 2)))
