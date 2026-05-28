import pytest
import torch

from likeness_metrics import identity


def test_identity_metrics():
    e = torch.nn.functional.normalize(torch.randn(4, 16, dtype=torch.float64), dim=-1)
    assert identity.csim(e[0], e[0]).item() == pytest.approx(1)
    d = identity.drift(e)
    assert d.shape == (4,) and d[0].item() == pytest.approx(1)
    sims = e @ e.T
    assert identity.cross_view(e).item() == pytest.approx(((sims.sum() - 4) / 12).item())
    with pytest.raises(ValueError):
        identity.cross_view(e[:1])
