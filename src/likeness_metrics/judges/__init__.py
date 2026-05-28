"""Pretrained networks that score other images ("judges"), in PyTorch. Weights come from ``weights.fetch``."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable

from .. import weights


def cached_judge(weights_for: str | Callable[..., Iterable[str]]):
    """Decorate a judge's ``load(...)``: build it once per arguments, and record the weights it uses
    (``weights.path``) on every call, cached or not, so every report's provenance lists them."""

    def wrap(build):
        cached = functools.lru_cache(maxsize=8)(build)

        @functools.wraps(build)
        def load(*args):
            names = weights_for(*args) if callable(weights_for) else [weights_for]
            for name in names:
                weights.path(name)
            return cached(*args)

        load.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
        return load

    return wrap
