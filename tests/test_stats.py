import numpy as np
import pytest

from likeness_metrics import paired_bootstrap, summarize


def test_summary_and_determinism():
    v = np.random.default_rng(0).normal(5, 1, 400)
    s = summarize(v)
    assert s.n == 400 and s.mean == pytest.approx(v.mean())
    assert s.ci[0] < 5 < s.ci[1]
    assert summarize(v) == s
    assert summarize([3.0]).ci == (3.0, 3.0)
    with pytest.raises(ValueError, match="NaN"):
        summarize([1.0, np.nan])


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    b = rng.normal(30, 2, 200)
    better = paired_bootstrap(b + 0.5 + rng.normal(0, 0.1, 200), b)
    assert better.delta == pytest.approx(0.5, abs=0.05) and better.p_value < 0.001
    same = paired_bootstrap(b + rng.normal(0, 0.1, 200), b)
    assert same.ci[0] < 0 < same.ci[1] and same.p_value > 0.05
    with pytest.raises(ValueError, match="same samples"):
        paired_bootstrap([1.0, 2.0], [1.0])
