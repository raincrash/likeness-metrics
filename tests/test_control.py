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


def test_landmark_adherence_matches_nme_after_alignment():
    from likeness_metrics import tracking
    from likeness_metrics.geometry import umeyama
    g = torch.Generator().manual_seed(0)
    driver = torch.rand(3, 478, 2, generator=g, dtype=torch.float64) * 200
    noise = torch.randn(3, 478, 2, generator=g, dtype=torch.float64)
    out = driver + noise
    # a similarity-transformed copy scores the same as the copy itself: framing doesn't count
    r = torch.tensor(Rotation.from_euler("z", 20, degrees=True).as_matrix()[:2, :2])
    moved = 1.7 * out @ r.T + torch.tensor([40.0, -12])
    want = tracking.nme(umeyama(out, driver).apply(out), driver, tracking.interocular(driver, 33, 263))
    np.testing.assert_allclose(control.landmark_adherence(out, driver).numpy(), want.numpy(), rtol=1e-12)
    np.testing.assert_allclose(control.landmark_adherence(moved, driver).numpy(), want.numpy(), rtol=1e-9)
    assert control.landmark_adherence(driver, driver).abs().max() < 1e-12
    raw = control.landmark_adherence(out, driver, align="none")
    want_raw = tracking.nme(out, driver, tracking.interocular(driver, 33, 263))
    np.testing.assert_allclose(raw.numpy(), want_raw.numpy())
    per = control.landmark_adherence(out, driver, regions=tracking.REGIONS_MEDIAPIPE)
    assert set(per) == set(tracking.REGIONS_MEDIAPIPE) and per["mouth"].shape == (3,)


def test_landmark_adherence_on_motion_ignores_face_shape():
    g = torch.Generator().manual_seed(1)
    n_driver = torch.rand(478, 2, generator=g, dtype=torch.float64) * 100
    n_driver[[33, 263]] = torch.tensor([[30.0, 40], [70.0, 40]], dtype=torch.float64)
    n_output = n_driver + 3 * torch.randn(478, 2, generator=g, dtype=torch.float64)  # another person
    n_output[[33, 263]] = torch.tensor([[30.0, 40], [70.0, 40]], dtype=torch.float64)
    smile = torch.zeros(478, 2, dtype=torch.float64)
    smile[[61, 291]] = torch.tensor([[-2.0, -1], [2.0, -1]], dtype=torch.float64)  # mouth corners out and up
    same = control.landmark_adherence(n_output + smile, n_driver + smile,
                                      output_neutral=n_output, driver_neutral=n_driver)
    assert same.item() < 1e-3  # same motion, different faces (alignment leaves a tiny residual)
    assert control.landmark_adherence(n_output + smile, n_driver + smile).item() > 0.05  # shapes differ
    missed = control.landmark_adherence(n_output, n_driver + smile,
                                        output_neutral=n_output, driver_neutral=n_driver)
    assert missed.item() > 10 * same.item()
    with pytest.raises(ValueError):
        control.landmark_adherence(n_output, n_driver, output_neutral=n_output)
