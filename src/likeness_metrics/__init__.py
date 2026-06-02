"""Evaluation metrics and benchmark protocols for digital-human avatars.

Each evaluation question is a module: ``appearance``, ``identity``, ``control``, ``speech``, ``temporal``,
``geometry``, ``realism``, ``tracking``, ``dynamics``, ``efficiency`` (and ``regions`` for per-region
masks). Protocols, reports and statistics are at the top level; benchmark protocols are in
``likeness_metrics.protocols``.
"""

from importlib.metadata import PackageNotFoundError, version

from . import (
    appearance,
    control,
    dynamics,
    efficiency,
    geometry,
    identity,
    realism,
    regions,
    speech,
    temporal,
    tracking,
)
from .protocol import Protocol
from .report import Report, compare, table
from .stats import Comparison, Summary, paired_bootstrap, summarize

try:
    __version__ = version("likeness-metrics")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0+unknown"

__all__ = [
    "Comparison", "Protocol", "Report", "Summary", "appearance", "compare", "control", "dynamics", "efficiency",
    "geometry",
    "identity", "paired_bootstrap", "realism", "regions", "speech", "summarize", "table", "temporal", "tracking",
]
