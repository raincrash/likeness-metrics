import time

import torch

from likeness_metrics import efficiency


def test_time_fn(device):
    x = torch.rand(256, 256, device=device)
    t = efficiency.time_fn(lambda: x @ x, device=device, warmup=2, iters=20)
    assert t.n == 20 and 0 < t.min_ms <= t.p50_ms <= t.p95_ms and t.fps > 0 and t.device
    slow = efficiency.time_fn(lambda: time.sleep(0.005), warmup=0, iters=5)
    assert 4.5 <= slow.p50_ms < 100  # sleeps overshoot on loaded machines (20 ms on CI's macOS runners)


def test_memory_and_size(device, tmp_path):
    mem = efficiency.peak_memory(lambda: torch.ones(1 << 20, device=device), device=device)
    assert mem is None if device.type == "cpu" else mem >= 4 << 20
    m = torch.nn.Linear(10, 5)
    assert efficiency.parameter_count(m) == 55 == efficiency.parameter_count(m.state_dict())
    (tmp_path / "a.bin").write_bytes(b"x" * 100)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"x" * 50)
    assert efficiency.size_on_disk(tmp_path / "a.bin") == 100 and efficiency.size_on_disk(tmp_path) == 150
