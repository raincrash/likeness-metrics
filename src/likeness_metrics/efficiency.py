"""Efficiency: how fast an avatar renders, how much memory it takes, how big it is.

Timings synchronise the device around every call, so they measure the work and not the queueing. Report the
device and resolution with every number; ``device_name`` gives a readable one.
"""

from __future__ import annotations

import platform
import statistics
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device | str) -> str:
    device = torch.device(device)
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple {platform.machine()} GPU (MPS)"
    return platform.processor() or platform.machine()


@dataclass(frozen=True)
class Timing:
    """Milliseconds per call over ``n`` timed calls, after ``warmup`` untimed ones."""

    n: int
    warmup: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    fps: float  # 1000 / p50
    device: str

    def to_dict(self) -> dict:
        return asdict(self)


def time_fn(fn: Callable[[], object], *, device: torch.device | str = "cpu", warmup: int = 10,
            iters: int = 100) -> Timing:
    """Time ``fn()`` (e.g. one render) on ``device``. Runs under ``torch.inference_mode``."""
    if iters < 1 or warmup < 0:
        raise ValueError("time_fn needs iters >= 1 and warmup >= 0")
    device = torch.device(device)
    times = []
    with torch.inference_mode():
        for i in range(warmup + iters):
            _sync(device)
            t0 = time.perf_counter()
            fn()
            _sync(device)
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p50 = statistics.median(times)
    return Timing(
        n=iters, warmup=warmup, mean_ms=statistics.fmean(times), p50_ms=p50,
        p95_ms=times[min(len(times) - 1, round(0.95 * (len(times) - 1)))], min_ms=times[0],
        fps=1000 / p50 if p50 > 0 else float("inf"), device=device_name(device),
    )


def peak_memory(fn: Callable[[], object], *, device: torch.device | str) -> int | None:
    """Peak device memory in bytes allocated by tensors while ``fn()`` runs (CUDA: exact peak).

    MPS has no peak counter, so this returns the memory still allocated right after ``fn`` (a lower bound);
    on the CPU it returns ``None``: measure process memory with an external tool instead.
    """
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        fn()
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) - base
    if device.type == "mps":
        torch.mps.synchronize()
        base = torch.mps.current_allocated_memory()
        result = fn()
        torch.mps.synchronize()
        used = torch.mps.current_allocated_memory() - base
        del result
        return max(used, 0)
    return None


def parameter_count(model: torch.nn.Module | Mapping[str, torch.Tensor]) -> int:
    """Number of values in a module's parameters and buffers, or in a state dict / dict of tensors."""
    if isinstance(model, torch.nn.Module):
        tensors = list(model.parameters()) + list(model.buffers())
    else:
        tensors = [t for t in model.values() if isinstance(t, torch.Tensor)]
    return sum(t.numel() for t in tensors)


def size_on_disk(path: str | Path) -> int:
    """Bytes of a file, or of every file under a directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
