"""Versioned benchmark protocols, by name."""

from __future__ import annotations

from ..protocol import Protocol
from .cross import CrossReenact
from .geometry import ScanToMesh
from .paired import InstaHeldOut, PairedImages
from .speech import Speech3D, TalkingVideo

PROTOCOLS: dict[str, type[Protocol]] = {
    p.name: p for p in (PairedImages, InstaHeldOut, CrossReenact, TalkingVideo, Speech3D, ScanToMesh)
}


def get(name: str) -> type[Protocol]:
    """A protocol class by name, with or without its version suffix (``insta-heldout`` or ``insta-heldout-v1``)."""
    for key, cls in PROTOCOLS.items():
        if name in (key, f"{key}-v{cls.version}"):
            return cls
    known = ", ".join(f"{k}-v{c.version}" for k, c in PROTOCOLS.items())
    raise KeyError(f"unknown protocol {name!r}; known: {known}")
