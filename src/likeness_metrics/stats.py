"""Summaries with bootstrap confidence intervals, and paired comparisons between two methods.

Statistics run on the CPU in float64 whatever device the scores came from. Resampling is seeded, so the same
values always give the same interval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from ._tensor import values as _as_values

_CHUNK = 1000  # bootstrap resamples drawn at a time, to bound memory on large sample counts


@dataclass(frozen=True)
class Summary:
    """Aggregate of per-sample values. ``ci`` is a percentile bootstrap interval of the mean."""

    n: int
    mean: float
    std: float
    median: float
    min: float
    max: float
    ci: tuple[float, float]
    ci_level: float

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Summary:
        return cls(**{**d, "ci": tuple(d["ci"])})


@dataclass(frozen=True)
class Comparison:
    """Paired difference ``a - b`` over the same samples, with a bootstrap interval and two-sided p-value."""

    n: int
    delta: float
    ci: tuple[float, float]
    ci_level: float
    p_value: float


def _values(x) -> torch.Tensor:
    v = _as_values(x)
    if v.numel() == 0:
        raise ValueError("no values to summarize")
    bad = ~torch.isfinite(v)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} of {v.numel()} values are NaN or infinite (a PSNR of an exact copy is "
                         "infinite: cap it with psnr(..., max_db=...) or leave those samples out)")
    return v


def _boot_means(v: torch.Tensor, n_boot: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    out = []
    for start in range(0, n_boot, _CHUNK):
        idx = torch.randint(0, v.numel(), (min(_CHUNK, n_boot - start), v.numel()), generator=g)
        out.append(v[idx].mean(dim=1))
    return torch.cat(out)


def _interval(means: torch.Tensor, level: float) -> tuple[float, float]:
    q = torch.tensor([(1 - level) / 2, (1 + level) / 2], dtype=means.dtype)
    lo, hi = torch.quantile(means, q).tolist()
    return lo, hi


def summarize(values, *, ci_level: float = 0.95, n_boot: int = 10_000, seed: int = 0) -> Summary:
    """Mean, spread and a bootstrap confidence interval of the mean. NaN and infinite values raise instead of
    being dropped."""
    v = _values(values)
    return Summary(
        n=v.numel(), mean=v.mean().item(), std=v.std().item() if v.numel() > 1 else 0.0,
        median=torch.quantile(v, 0.5).item(), min=v.min().item(), max=v.max().item(),
        ci=_interval(_boot_means(v, n_boot, seed), ci_level), ci_level=ci_level,
    )


def paired_bootstrap(a, b, *, ci_level: float = 0.95, n_boot: int = 10_000, seed: int = 0) -> Comparison:
    """Is method ``a`` different from ``b`` on the same samples? ``a`` and ``b`` are aligned per-sample scores.

    The p-value is the share of resampled mean differences, centred on zero, at least as extreme as the observed
    one (with the usual +1 correction, so it is never exactly 0).
    """
    a, b = _values(a), _values(b)
    if a.shape != b.shape:
        raise ValueError(f"paired values need the same samples: {a.numel()} vs {b.numel()}")
    if a.numel() < 2:
        raise ValueError("a paired comparison needs at least 2 samples")
    d = a - b
    means = _boot_means(d, n_boot, seed)
    delta = d.mean().item()
    extreme = (means - delta).abs() >= abs(delta)
    return Comparison(
        n=d.numel(), delta=delta, ci=_interval(means, ci_level), ci_level=ci_level,
        p_value=(extreme.sum().item() + 1) / (means.numel() + 1),
    )
