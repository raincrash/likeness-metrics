import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from likeness_metrics import control


def test_control_metrics():
    assert control.expression_distance([0.1, 0.5], [0.3, 0.5]).item() == pytest.approx(0.1)
    r1 = Rotation.from_euler("y", 10, degrees=True).as_matrix()
    r2 = Rotation.from_euler("y", 25, degrees=True).as_matrix()
    assert control.rotation_angle(r1, r2).item() == pytest.approx(15)
    assert control.rotation_angle(r1, r1).item() == pytest.approx(0, abs=1e-5)
    assert control.keypoint_distance([[0, 0], [1, 1]], [[3, 4], [1, 1]]).item() == pytest.approx(2.5)


def test_gaze_proxy_formula():
    from likeness_metrics.judges.mediapipe import BLENDSHAPES
    b = torch.zeros(52, dtype=torch.float64)
    b[BLENDSHAPES.index("eyeLookOutLeft")] = 0.6  # left eye looks to the person's left
    b[BLENDSHAPES.index("eyeLookInRight")] = 0.4  # right eye too
    b[BLENDSHAPES.index("eyeLookUpLeft")] = b[BLENDSHAPES.index("eyeLookUpRight")] = 0.2
    g = control.gaze(b)
    assert g.tolist() == pytest.approx([0.5, 0.2])
    assert control.gaze_distance(g, torch.zeros(2)).item() == pytest.approx((0.5**2 + 0.2**2) ** 0.5)


def test_gaze_proxy_mirrors_on_real_frames():
    from pathlib import Path

    from conftest import INSTA, needs_weights

    from likeness_metrics._io import read_rgb
    needs_weights("mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    from likeness_metrics.judges.mediapipe import Tracker
    xs, mxs = [], []
    with Tracker() as t:
        for n in range(0, 1500, 50):
            im = read_rgb(Path(INSTA) / f"{n:05d}.png")
            f, m = t(im), t(im.flip(1))
            if f is not None and m is not None:
                xs.append(control.gaze(f.blendshapes)[0].item())
                mxs.append(control.gaze(m.blendshapes)[0].item())
    assert np.corrcoef(xs, mxs)[0, 1] < -0.8  # mirroring the image flips horizontal gaze
