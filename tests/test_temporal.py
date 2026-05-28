import numpy as np
import pytest

from likeness_metrics import temporal


def test_jitter():
    t = np.arange(10.0)[:, None, None]
    smooth = np.broadcast_to(t * [1.0, 2.0], (10, 5, 2))
    assert temporal.jitter(smooth).item() == pytest.approx(0.0)
    shaky = smooth.copy()
    shaky[::2] += [0.0, 1.0]  # alternating 1-unit offset: |second difference| = 2 every frame
    assert temporal.jitter(shaky).item() == pytest.approx(2.0)
    assert temporal.jitter(shaky, fps=30).item() == pytest.approx(2.0 * 900)
    with pytest.raises(ValueError):
        temporal.jitter(smooth[:2])
