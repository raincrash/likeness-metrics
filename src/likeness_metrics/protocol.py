"""Benchmark protocols: a fixed way of scoring samples, with a version and a hash of its parameters.

A protocol subclass names its metrics and their direction, sets default parameters and scores one sample::

    class HeldOut(Protocol):
        name, version = "insta-heldout", 1
        metrics = {"psnr": "higher", "ssim": "higher"}
        defaults = {"data_range": 1.0}

        def score(self, sample):
            args = sample["render"], sample["image"], sample["face"], self.params["data_range"]
            return {"psnr": appearance.psnr(*args), "ssim": appearance.ssim(*args)}

    report = HeldOut().evaluate(samples, method="mine")   # samples: (id, sample) pairs

Any parameter that differs from the defaults changes ``hash``, so reports made under different settings refuse
to be tabulated or compared together.

``score`` may return ``None`` for a metric that doesn't apply to a sample (a mouth-interior score on a frame
with the mouth closed). It is stored as ``null`` and left out of that metric's summary, whose ``n`` says how
many samples it covers.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

from . import weights
from .report import Report
from .stats import summarize


class Protocol(ABC):
    name: ClassVar[str]
    version: ClassVar[int]
    metrics: dict[str, str]  # metric -> "higher" or "lower" is better; a subclass may set it per instance
    defaults: ClassVar[dict[str, Any]] = {}

    def __init__(self, device: str | None = None, **params: Any):
        """``params`` override ``defaults`` (and change the hash); ``device`` only says where to compute."""
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise TypeError(f"{self.id} has no parameters {sorted(unknown)}; it takes {sorted(self.defaults)}")
        self.params = {**self.defaults, **{k: _coerce(self.id, k, v, self.defaults[k]) for k, v in params.items()}}
        self.device = device or "cpu"
        for attr in ("metrics", "set_metrics"):  # class-level dicts: copy so mutation can't leak across protocols
            if hasattr(self, attr):
                setattr(self, attr, dict(getattr(self, attr)))

    @property
    def id(self) -> str:
        return f"{self.name}-v{self.version}"

    @property
    def hash(self) -> str:
        """Of the name, version, parameters and metric set: anything that changes what a number means."""
        blob = json.dumps({"name": self.name, "version": self.version, "params": self.params,
                           "metrics": sorted(self.metrics), "set_metrics": sorted(self.set_metrics)},
                          sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    #: Set-level metrics (one value for all samples) and their direction; filled by ``score_set``.
    set_metrics: dict[str, str] = {}

    @abstractmethod
    def score(self, sample: Mapping[str, Any]) -> dict[str, float | None]:
        """Every metric in ``metrics`` for one sample."""

    def begin(self) -> None:  # noqa: B027 (optional hook)
        """Called before the first sample: reset anything ``score`` collects for ``score_set``."""

    def score_set(self) -> dict[str, float]:
        """Set-level metrics, after every sample was scored. Only metrics in ``set_metrics``."""
        return {}

    def end(self) -> None:  # noqa: B027 (optional hook)
        """Called after the run, also when it fails: release what ``begin`` acquired (judges, files)."""

    def evaluate(self, samples: Iterable[tuple[str, Mapping[str, Any]]], method: str, **summary_kwargs) -> Report:
        """Score ``(sample_id, sample)`` pairs, summarize each metric. ``summary_kwargs`` go to ``summarize``."""
        weights.USED.clear()
        self.notes: list[str] = []  # anything a reader of the report should know (written to provenance)
        ids: list[str] = []
        scores: dict[str, list[float | None]] = {m: [] for m in self.metrics}
        try:
            self.begin()
            for sid, sample in samples:
                try:
                    got = self.score(sample)
                except (ValueError, RuntimeError) as e:  # name the sample; keep the original as the cause
                    try:
                        named = type(e)(f"{sid}: {e}")
                    except Exception:  # noqa: BLE001 (exception types with other constructors: re-raise as is)
                        raise e from None
                    raise named from e
                if set(got) != set(self.metrics):
                    raise ValueError(f"{self.id} scored {sorted(got)} for {sid!r}, "
                                     f"expected {sorted(self.metrics)}")
                ids.append(str(sid))
                for m in self.metrics:
                    scores[m].append(None if got[m] is None else float(got[m]))
            if len(set(ids)) != len(ids):
                raise ValueError("sample ids must be unique")
            aggregate = {k: float(v) for k, v in self.score_set().items()}
        finally:
            self.end()
        report = Report(
            protocol=self.id, protocol_hash=self.hash, params=dict(self.params), method=method,
            directions={**self.metrics, **self.set_metrics}, sample_ids=ids, samples=scores, aggregate=aggregate,
            summary={m: summarize([x for x in v if x is not None], **summary_kwargs)
                     for m, v in scores.items() if any(x is not None for x in v)},
        )
        report.provenance["device"] = str(self.device)
        report.provenance["weights"] = dict(weights.USED)  # name -> sha256 of every judge network used
        if self.notes:
            report.provenance["notes"] = list(self.notes)
        return report


def _coerce(protocol: str, key: str, value: Any, default: Any) -> Any:
    """A parameter value checked against its default's type (ints accepted for floats), so ``background=0``
    and ``background=0.0`` hash alike and ``control="yes"`` is an error rather than a silent truthy string."""
    if hasattr(value, "item") and not isinstance(value, (list, tuple, str)):  # numpy / torch scalars
        value = value.item()
    if value is None:
        return value
    if default is None:  # optional number (e.g. trim): normalise ints so 5 and 5.0 hash alike
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{protocol}: {key} must be a number or null, got {value!r}")
        return float(value)
    if isinstance(default, bool):
        ok = isinstance(value, bool)
    elif isinstance(default, float):
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        rgb = isinstance(value, (list, tuple)) and len(value) == 3 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)
        ok = number or rgb  # a grey level, or an RGB triple (backgrounds)
        value = float(value) if number else [float(x) for x in value] if rgb else value
    elif isinstance(default, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(default, (list, tuple)):
        ok = isinstance(value, (list, tuple))
        value = list(value) if ok else value
    else:
        ok = isinstance(value, type(default))
    if not ok:
        raise TypeError(f"{protocol}: {key} must be {type(default).__name__} like its default "
                        f"{json.dumps(default)}, got {value!r}")
    return value
