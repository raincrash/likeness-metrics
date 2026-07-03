"""Reports: per-sample scores, summaries and provenance as JSON; tables and paired comparisons across reports."""

from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .stats import Comparison, Summary, paired_bootstrap

SCHEMA = 1


def provenance() -> dict:
    """What produced a report: library and dependency versions, Python, platform, time (UTC)."""
    def v(pkg: str) -> str | None:
        try:
            return version(pkg)
        except PackageNotFoundError:
            return None

    return {
        "likeness_metrics": v("likeness-metrics"), "torch": v("torch"), "numpy": v("numpy"),
        "python": platform.python_version(), "platform": platform.platform(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@dataclass
class Report:
    """One method scored under one protocol. ``samples[metric][i]`` is the score of ``sample_ids[i]``."""

    protocol: str
    protocol_hash: str
    params: dict
    method: str
    directions: dict[str, str]  # metric -> "higher" or "lower" is better
    sample_ids: list[str]
    samples: dict[str, list[float | None]]  # None: the metric doesn't apply to that sample
    summary: dict[str, Summary]
    provenance: dict = field(default_factory=provenance)
    #: Metrics of the whole set rather than per sample (FID, KID, CMMD): one number each, no interval.
    aggregate: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA, "protocol": self.protocol, "protocol_hash": self.protocol_hash,
            "params": self.params, "method": self.method, "directions": self.directions,
            "summary": {k: s.to_dict() for k, s in self.summary.items()},
            "aggregate": self.aggregate, "sample_ids": self.sample_ids, "samples": self.samples,
            "provenance": self.provenance,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Report:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unsupported report schema {d.get('schema')!r} (expected {SCHEMA})")
        return cls(
            protocol=d["protocol"], protocol_hash=d["protocol_hash"], params=d["params"], method=d["method"],
            directions=d["directions"], sample_ids=d["sample_ids"], samples=d["samples"],
            summary={k: Summary.from_dict(s) for k, s in d["summary"].items()}, provenance=d["provenance"],
            aggregate=d.get("aggregate", {}),
        )

    def save(self, path: str | Path) -> None:
        """Write the report as standard JSON: any non-finite number is written as ``null``."""
        Path(path).write_text(json.dumps(_finite(self.to_dict()), indent=1, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Report:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _finite(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def _value(r: Report, m: str) -> float | None:
    """A metric's headline number: the per-sample mean, or the set-level value."""
    return r.summary[m].mean if m in r.summary else r.aggregate.get(m)


def _tex(text: str) -> str:
    """Escape LaTeX's special characters in a name (method or metric)."""
    for ch, sub in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        text = text.replace(ch, sub)
    return text


def _same_protocol(reports: list[Report]) -> None:
    hashes = {(r.protocol, r.protocol_hash) for r in reports}
    if len(hashes) > 1:
        raise ValueError(f"reports use different protocols or parameters: {sorted(hashes)}")


def compare(a: Report, b: Report, metric: str, **kwargs) -> Comparison:
    """Paired bootstrap of ``a - b`` on ``metric`` over the samples both reports scored."""
    _same_protocol([a, b])
    for r in (a, b):
        if metric not in r.samples:
            kind = "a set-level metric (one value per run), which has no samples to pair" \
                if metric in r.aggregate else "not in the report"
            raise ValueError(f"{metric!r} is {kind} ({r.method})")
    ib = {sid: i for i, sid in enumerate(b.sample_ids)}
    shared = [(i, ib[sid]) for i, sid in enumerate(a.sample_ids) if sid in ib
              and a.samples[metric][i] is not None and b.samples[metric][ib[sid]] is not None]
    if not shared:
        raise ValueError(f"the reports share no scored samples for {metric!r}")
    va = [a.samples[metric][i] for i, _ in shared]
    vb = [b.samples[metric][j] for _, j in shared]
    return paired_bootstrap(va, vb, **kwargs)


def table(reports: list[Report], metrics: list[str] | None = None, *, fmt: str = "markdown", digits: int = 3,
          ci: bool = True) -> str:
    """Methods as rows, metrics as columns (mean, with the CI half-width when ``ci``); best value in bold."""
    if fmt not in ("markdown", "latex"):
        raise ValueError(f"fmt must be 'markdown' or 'latex', not {fmt!r}")
    _same_protocol(reports)
    metrics = metrics or list(reports[0].directions)
    unknown = [m for m in metrics if all(m not in r.directions for r in reports)]
    if unknown:
        raise ValueError(f"not in the reports: {', '.join(map(repr, unknown))}; "
                         f"metrics: {sorted(reports[0].directions)}")
    arrow = ({"higher": "↑", "lower": "↓"} if fmt == "markdown"
             else {"higher": r"$\uparrow$", "lower": r"$\downarrow$"})
    name = _tex if fmt == "latex" else str
    head = ["method"] + [f"{name(m)} {arrow.get(reports[0].directions.get(m, ''), '')}".strip() for m in metrics]

    best = {}
    for m in metrics:
        means = [_value(r, m) for r in reports if _value(r, m) is not None]
        pick = {"higher": max, "lower": min}.get(reports[0].directions.get(m, ""))
        best[m] = pick(means) if pick and len(means) > 1 else None

    def fnum(v: float) -> str:
        text = f"{v:.{digits}f}"
        if v != 0 and float(text) == 0:  # too small for the fixed format: fall back to significant digits
            return f"{v:.{digits}g}"
        return text

    def cell(r: Report, m: str) -> str:
        v = _value(r, m)
        if v is None:
            return "–"
        text = fnum(v)
        if ci and m in r.summary:
            s = r.summary[m]
            text += (" ± " if fmt == "markdown" else r" $\pm$ ") + fnum((s.ci[1] - s.ci[0]) / 2)
        if best[m] is not None and v == best[m]:
            text = f"**{text}**" if fmt == "markdown" else rf"\textbf{{{text}}}"
        return text

    rows = [[name(r.method)] + [cell(r, m) for m in metrics] for r in reports]
    if fmt == "markdown":
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
    else:
        lines = [r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule", " & ".join(head) + r" \\",
                 r"\midrule", *(" & ".join(row) + r" \\" for row in rows), r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)
