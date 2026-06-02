"""Motion dynamics on synthetic motion with known speed and acceleration, and MediaPipe's hand judge."""

import math
from pathlib import Path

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


def test_blinks_count_runs_of_closed_eyes():
    fps = 25
    ear = torch.full((25 * 60,), 0.3, dtype=torch.float64)  # one minute, eyes open
    for start, length in ((100, 4), (500, 6), (900, 3), (1200, 50)):  # three blinks; 2 s closed is no blink
        ear[start:start + length] = 0.1
    ear[300] = float("nan")
    s = dynamics.blinks(ear, fps)
    assert s.blinks == 3 and s.rate == pytest.approx(3 / ((25 * 60 - 1) / fps / 60))
    assert s.duration == pytest.approx((4 + 6 + 3) / 3 / fps) and s.open_ear == pytest.approx(0.3)
    assert math.isnan(dynamics.blinks(torch.full((50,), 0.3, dtype=torch.float64), fps).duration)


def test_eye_aspect_ratio_on_a_drawn_eye():
    lm = torch.zeros(1, 68, 2, dtype=torch.float64)
    for eye in (range(36, 42), range(42, 48)):  # corners 4 apart, lids 1 above and below: EAR = (2 + 2) / 8
        i = list(eye)
        lm[0, i] = torch.tensor([[0, 0], [1, -1], [3, -1], [4, 0], [3, 1], [1, 1]], dtype=torch.float64)
    assert dynamics.eye_aspect_ratio(lm, "68").item() == pytest.approx(0.5)


def test_pose_diversity_recovers_angle_spread():
    t = torch.linspace(0, 2 * math.pi, 200, dtype=torch.float64)
    yaw, pitch, roll = 20 * torch.sin(t), 5 * torch.cos(t), torch.zeros_like(t)

    def rot(axis: int, deg: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(torch.deg2rad(deg)), torch.sin(torch.deg2rad(deg))
        r = torch.eye(3, dtype=torch.float64).repeat(len(deg), 1, 1)
        i, j = [k for k in range(3) if k != axis]
        r[:, i, i], r[:, j, j], r[:, i, j], r[:, j, i] = c, c, -s, s
        return r if axis != 1 else r.transpose(1, 2)

    r = rot(2, roll) @ rot(1, yaw) @ rot(0, pitch)
    np.testing.assert_allclose(dynamics.euler_angles(r).numpy(), torch.stack([yaw, pitch, roll], -1).numpy(),
                               atol=1e-9)
    d = dynamics.pose_diversity(r)
    assert d["yaw"] == pytest.approx(yaw.std().item()) and d["pitch"] == pytest.approx(pitch.std().item())
    assert d["roll"] == pytest.approx(0, abs=1e-9)


def test_blinks_agree_with_mediapipe_blink_scores_on_the_demo_clip():
    """On syncnet_python's demo clip (see test_speech.py), the EAR blinks are the runs where MediaPipe's own
    eyeBlink blendshapes pass 0.5: 11 of each."""
    from pathlib import Path

    from likeness_metrics import control
    from likeness_metrics._io import list_images, read_rgb
    from likeness_metrics.judges.mediapipe import BLENDSHAPES
    needs_weights("mediapipe-face-landmarker")
    demo = Path.home() / ".cache" / "likeness-metrics" / "testdata" / "syncnet-demo" / "frames"
    if not demo.exists():
        pytest.skip("syncnet demo clip not on this machine")
    faces = control.read([read_rgb(p) for p in list_images(demo)])
    lm = torch.stack([f.landmarks.double() for f in faces])
    bs = torch.stack([f.blendshapes for f in faces])
    shut = ((bs[:, BLENDSHAPES.index("eyeBlinkLeft")] + bs[:, BLENDSHAPES.index("eyeBlinkRight")]) / 2 > 0.5)
    runs = int((shut[1:] & ~shut[:-1]).sum() + shut[0])
    assert dynamics.blinks(lm, 25).blinks == dynamics.blinks(lm[..., :2], 25).blinks == runs == 11


def test_blinks_survive_head_turns_with_3d_landmarks():
    """INSTA person_0004's first minute turns the head up to 60 degrees. Checked by eye, it holds 11 clear
    blinks and one borderline; 3D EAR finds those 12 at any threshold from 0.5 to 0.6. 2D EAR balloons on the
    turns and miscounts, and MediaPipe's blendshapes miss the blinks on turned heads (9)."""
    from conftest import INSTA

    from likeness_metrics import control
    from likeness_metrics._io import list_images, read_rgb
    needs_weights("mediapipe-face-landmarker")
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    faces = control.read([read_rgb(p) for p in list_images(INSTA)[:1500]])
    lm = torch.stack([f.landmarks.double() if f else torch.full((478, 3), float("nan"), dtype=torch.float64)
                      for f in faces])
    assert all(dynamics.blinks(lm, 25, ratio=r).blinks == 12 for r in (0.5, 0.55, 0.6))
    assert dynamics.blinks(lm[..., :2], 25).blinks != 12
