import numpy as np
import pytest

from likeness_metrics import tracking


def test_nme_interocular_and_bbox():
    gt = np.zeros((68, 2))
    gt[36], gt[45] = [0, 0], [10, 0]
    gt[0], gt[1] = [0, -5], [10, 5]  # bbox 10 x 10
    pred = gt + [3, 4]  # every point off by 5
    assert tracking.nme(pred, gt, tracking.interocular(gt)).item() == pytest.approx(0.5)
    assert tracking.nme(pred, gt, "bbox").item() == pytest.approx(0.5)
    with pytest.raises(ValueError):
        tracking.nme(pred, gt, "pupils")


def test_nme_batched(device):
    rng = np.random.default_rng(0)
    gt = rng.random((5, 68, 2)).astype(np.float32)
    pred = gt + rng.normal(0, 0.01, gt.shape).astype(np.float32)
    import torch
    g, p = torch.tensor(gt, device=device), torch.tensor(pred, device=device)
    nme = tracking.nme(p, g, tracking.interocular(g))
    assert nme.shape == (5,) and nme.device.type == device.type
    one = tracking.nme(pred[3], gt[3], tracking.interocular(gt[3])).item()
    assert nme[3].item() == pytest.approx(one, rel=1e-5)


def test_auc_and_failure_rate():
    assert tracking.auc(np.zeros(10), 0.08).item() == pytest.approx(1.0, abs=1e-3)
    assert tracking.auc(np.full(10, 0.2), 0.08).item() == 0.0
    # uniform errors on [0, 0.08]: CED is a ramp, area 1/2
    assert tracking.auc(np.linspace(0, 0.08, 10_001), 0.08).item() == pytest.approx(0.5, abs=1e-3)
    assert tracking.failure_rate([0.01, 0.05, 0.09, 0.2], 0.08).item() == 0.5


def test_tracking_regions_and_reprojection():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0, 100, (68, 2))
    pred = gt.copy()
    pred[48:68] += [3, 4]  # only the mouth is off
    by = tracking.nme_by_region(pred, gt, "bbox")
    assert by["jaw"].item() == 0 and by["mouth"].item() > 0
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    pts = rng.uniform(-0.1, 0.1, (10, 3)) + [0, 0, 1]
    uv = tracking.project(pts, k)
    assert tracking.reprojection_error(pts, uv, k).item() == pytest.approx(0, abs=1e-9)
    m = np.eye(4)
    m[0, 3] = 0.01  # 1 cm sideways at 1 m: ~5 px
    assert tracking.reprojection_error(pts, uv, k, m).item() == pytest.approx(5, rel=0.1)
