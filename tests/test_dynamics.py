"""Motion dynamics on synthetic motion with known speed and acceleration, and MediaPipe's hand judge."""

import math

import numpy as np
import pytest
import torch
from conftest import needs_weights

from likeness_metrics import dynamics, regions, weights

FPS = 25.0


def face(t: int, seed: int = 0) -> torch.Tensor:
    """A static random 478-point face with eye corners 40 px apart, repeated over t frames."""
    g = torch.Generator().manual_seed(seed)
    f = 100 + 60 * torch.rand(478, 2, generator=g, dtype=torch.float64)
    f[[33, 263]] = torch.tensor([[110.0, 120], [150, 120]], dtype=torch.float64)
    return f.expand(t, 478, 2).clone()


def test_constant_velocity_has_known_speed_and_no_acceleration():
    x = face(10)
    x += torch.arange(10, dtype=torch.float64)[:, None, None] * torch.tensor([3.0, 4.0], dtype=torch.float64)
    s = dynamics.head(x, FPS)
    assert s.speed_mean == pytest.approx(5 * FPS / 40) and s.speed_std == pytest.approx(0, abs=1e-12)
    assert s.accel_mean == pytest.approx(0, abs=1e-9) and s.frames == 9
    px = dynamics.motion(x[:, :5], FPS)  # unscaled: pixels per second
    assert px.speed_mean == pytest.approx(5 * FPS)


def test_sinusoid_matches_its_analytic_speed_and_acceleration():
    # x(t) = A sin(w t): mean |v| over whole periods is (2/pi) A w, mean |a| is (2/pi) A w^2 (finite
    # differences approach both at high frame rates)
    a, f, fps, t = 2.0, 1.0, 1000.0, 2000
    w = 2 * math.pi * f
    pos = a * torch.sin(w * torch.arange(t, dtype=torch.float64) / fps)
    x = torch.stack([pos, torch.zeros(t, dtype=torch.float64)], -1)[:, None, :]
    s = dynamics.motion(x, fps)
    assert s.speed_mean == pytest.approx(2 / math.pi * a * w, rel=1e-3)
    assert s.accel_mean == pytest.approx(2 / math.pi * a * w**2, rel=1e-3)


def test_lips_and_brows_ignore_head_motion():
    t = 30
    still, moving = face(t), face(t)
    open_ = 2 * torch.sin(torch.arange(t, dtype=torch.float64) / 3)
    for x in (still, moving):
        n = len(dynamics.LIPS["mediapipe"])
        x[:, dynamics.LIPS["mediapipe"], 1] += open_[:, None] * torch.linspace(-1, 1, n, dtype=torch.float64)
    ang = 0.2 * torch.sin(torch.arange(t, dtype=torch.float64) / 5)  # the head nods, turns and moves away
    rot = torch.stack([torch.stack([ang.cos(), -ang.sin()], -1), torch.stack([ang.sin(), ang.cos()], -1)], -2)
    scale = 1 + 0.3 * torch.arange(t, dtype=torch.float64) / t
    shift = torch.stack([5 * torch.arange(t, dtype=torch.float64), torch.zeros(t, dtype=torch.float64)], -1)
    moving = scale[:, None, None] * moving @ rot.mT + shift[:, None]
    for fn in (dynamics.lips, dynamics.brows):
        a, b = fn(still, FPS), fn(moving, FPS)
        assert b.speed_mean == pytest.approx(a.speed_mean, rel=1e-6, abs=1e-9)
        assert b.accel_mean == pytest.approx(a.accel_mean, rel=1e-6, abs=1e-9)
    assert dynamics.brows(still, FPS).speed_mean == pytest.approx(0, abs=1e-9)
    assert dynamics.head(moving, FPS).speed_mean > 1 and dynamics.head(still, FPS).speed_mean == 0


def test_missing_frames_are_skipped_not_zero():
    x = face(12)
    x += torch.arange(12, dtype=torch.float64)[:, None, None] * 2.0
    full = dynamics.head(x, FPS)
    x[5] = float("nan")
    gap = dynamics.head(x, FPS)
    assert gap.frames == full.frames - 2 and gap.speed_mean == pytest.approx(full.speed_mean)
    assert gap.accel_mean == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValueError):
        dynamics.motion(torch.full((3, 4, 2), float("nan")), FPS)


def test_hand_uses_palm_length():
    t = 8
    h = torch.zeros(t, 21, 2, dtype=torch.float64)
    h[:, 9] = torch.tensor([0.0, 50.0], dtype=torch.float64)  # palm 50 px
    h += torch.arange(t, dtype=torch.float64)[:, None, None] * torch.tensor([10.0, 0], dtype=torch.float64)
    assert dynamics.hand(h, FPS).speed_mean == pytest.approx(10 * FPS / 50)


def test_mediapipe_hand_judge_matches_the_package():
    needs_weights("mediapipe-hand-landmarker")
    mp = pytest.importorskip("mediapipe")
    from likeness_metrics._io import read_rgb
    from likeness_metrics.judges.mediapipe import HandTracker
    path = weights.home() / "testdata" / "hands" / "woman_hands.jpg"
    if not path.exists():
        pytest.skip("MediaPipe's woman_hands.jpg sample not in the weights cache's testdata/hands")
    img = read_rgb(path)
    with HandTracker() as t:
        hands = t(img)
    assert len(hands) == 2 and all(h.landmarks.shape == (21, 3) and h.score > 0.9 for h in hands)
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(
        weights.path("mediapipe-hand-landmarker"))), num_hands=2)
    with vision.HandLandmarker.create_from_options(opts) as ref:
        pixels = np.ascontiguousarray((img.numpy() * 255).round().astype(np.uint8))  # the same decoded pixels
        raw = ref.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
    h, w = img.shape[:2]
    want = {s[0].category_name: np.array([[p.x * w, p.y * h] for p in lms])
            for lms, s in zip(raw.hand_landmarks, raw.handedness, strict=True)}
    for hand in hands:
        np.testing.assert_allclose(hand.landmarks[:, :2].numpy(), want[hand.handedness], atol=1e-9)
    tracks = dynamics.hand_tracks([hands, [], hands])
    assert set(tracks) == {"Left", "Right"} and torch.isnan(tracks["Left"][1]).all()


def test_summary_keys():
    x = face(6)
    x += torch.arange(6, dtype=torch.float64)[:, None, None]
    s = dynamics.summary(x, FPS)
    assert set(s) == {"head", "lips", "brows"} and s["head"]["frames"] == 5
    assert regions.OUTER_EYE_CORNERS["mediapipe"] == (33, 263)
