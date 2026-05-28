import os

import numpy as np
import pytest
import torch

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (
    ["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return torch.device(request.param)


def tol(device: torch.device) -> float:
    """Absolute tolerance vs float64 references: float32 on MPS."""
    return 1e-4 if device.type == "mps" else 1e-10


@pytest.fixture
def lpips_vgg(tmp_path, monkeypatch):
    """LPIPS (vgg) weights imported from local copies into a temporary cache; skips if they aren't on disk."""
    from pathlib import Path

    from likeness_metrics import weights
    from likeness_metrics.judges import lpips as judge

    hub = Path(torch.hub.get_dir()) / "checkpoints" / "vgg16-397923af.pth"
    try:
        import lpips as ref
        lin = Path(ref.__file__).parent / "weights" / "v0.1" / "vgg.pth"
    except ImportError:
        lin = None
    if not hub.exists() or lin is None:
        pytest.skip("VGG16 / LPIPS weights not available locally")
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path / "weights"))
    judge.load.cache_clear()
    weights.fetch("vgg16", accept_licence=True, source=hub)
    weights.fetch("lpips-vgg", accept_licence=True, source=lin)
    yield
    judge.load.cache_clear()


def needs_weights(*names: str) -> None:
    """Skip the test unless these weights are fetched (in the default cache)."""
    from likeness_metrics import weights

    for n in names:
        try:
            weights.path(n)
        except FileNotFoundError:
            pytest.skip(f"weights {n!r} not fetched")


#: Real-data tests run only where this test data is available; point the variables at it to run them.
#: LIKENESS_METRICS_INSTA: an INSTA subject's images/ folder (frames with alpha, e.g. person_0004).
#: LIKENESS_METRICS_OTHER_FACE: a folder of frames showing a different person (for identity tests).
INSTA = os.environ.get("LIKENESS_METRICS_INSTA", "/nonexistent")
OTHER_FACE = os.environ.get("LIKENESS_METRICS_OTHER_FACE", "/nonexistent")


def icosphere():
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(3):  # subdivide each triangle into four
        verts, mids, nf = list(v), {}, []
        for tri in f:
            m = []
            for i, j in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (min(i, j), max(i, j))
                if key not in mids:
                    mids[key] = len(verts)
                    verts.append((verts[i] + verts[j]) / 2)
                m.append(mids[key])
            a, b, c = tri
            nf += [[a, m[0], m[2]], [b, m[1], m[0]], [c, m[2], m[1]], [m[0], m[1], m[2]]]
        v, f = np.array(verts), np.array(nf)
    return v / np.linalg.norm(v, axis=1, keepdims=True) * 50, f  # radius 50 (mm)


def write_obj(path, v, f):
    with open(path, "w") as fh:
        fh.writelines(f"v {x} {y} {z}\n" for x, y, z in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
