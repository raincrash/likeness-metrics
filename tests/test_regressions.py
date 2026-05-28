"""Regression tests for defects found in the independent review (each test names the defect it pins down)."""

import json
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import INSTA, icosphere, needs_weights
from PIL import Image

import likeness_metrics as lm
from likeness_metrics import Report, cli, geometry, protocols, realism, speech, tracking
from likeness_metrics._io import read_landmarks, read_rgb
from likeness_metrics._mesh import read_obj, read_points
from likeness_metrics.protocol import Protocol

MPS = torch.backends.mps.is_available()
rng = np.random.default_rng(0)


# statistics ----------------------------------------------------------------------------------------------

@pytest.mark.skipif(not MPS, reason="no MPS")
def test_stats_accept_mps_scores():
    x = torch.rand(8, device="mps")
    assert lm.summarize(x).n == 8 and lm.paired_bootstrap(x, x * 0.9).n == 8


def test_infinite_values_raise_instead_of_poisoning_stats():
    with pytest.raises(ValueError, match="infinite"):
        lm.summarize([30.0, 31.0, float("inf")])
    with pytest.raises(ValueError, match="infinite"):
        lm.paired_bootstrap([30.0, float("inf")], [29.0, float("inf")])
    with pytest.raises(ValueError, match="at least 2"):
        lm.paired_bootstrap([0.5], [0.4])


def test_psnr_cap_keeps_means_finite():
    x = torch.rand(16, 16, 3, dtype=torch.float64)
    assert lm.appearance.psnr(x, x).item() == float("inf")
    assert lm.appearance.psnr(x, x, max_db=100).item() == 100


def test_nan_landmark_errors_are_not_successes():
    for fn in (lambda e: tracking.auc(e, 0.08), lambda e: tracking.failure_rate(e, 0.08)):
        with pytest.raises(ValueError, match="NaN"):
            fn([0.05, float("nan")])


# geometry ------------------------------------------------------------------------------------------------

def test_invert_is_batched():
    src = torch.randn(4, 20, 3, dtype=torch.float64)
    q = torch.linalg.qr(torch.randn(4, 3, 3, dtype=torch.float64)).Q
    q = q * torch.sign(torch.linalg.det(q))[:, None, None]
    t = geometry.umeyama(src, 2 * src @ q.mT + torch.randn(4, 1, 3, dtype=torch.float64))
    assert (geometry.invert(t).apply(t.apply(src)) - src).abs().max() < 1e-12


@pytest.mark.skipif(not MPS, reason="no MPS")
def test_geometry_runs_on_mps():
    d = "mps"
    geometry.fscore(torch.rand(50, 3, device=d), torch.rand(60, 3, device=d), 0.1)
    geometry.depth_errors(torch.rand(8, 8, device=d) + 1, torch.rand(8, 8, device=d) + 1)
    geometry.normal_errors(torch.rand(8, 8, 3, device=d), torch.rand(8, 8, 3, device=d))
    v, f = icosphere()
    geometry.vertex_normals(torch.tensor(v, dtype=torch.float32, device=d), torch.tensor(f, device=d))


def test_point_sets_must_be_single_and_finite():
    with pytest.raises(ValueError, match=r"\(N, D\)"):
        geometry.chamfer(torch.rand(2, 5, 3), torch.rand(2, 5, 3))
    with pytest.raises(ValueError, match="non-empty"):
        geometry.chamfer(torch.zeros(0, 3), torch.rand(5, 3))
    v, f = icosphere()
    with pytest.raises(ValueError, match="NaN"):
        geometry.point_to_surface([[float("nan"), 0, 0]], v, f)
    with pytest.raises(ValueError, match="coincident"):
        geometry.umeyama(np.ones((5, 3)), rng.normal(size=(5, 3)))
    with pytest.raises(ValueError, match="trim"):
        geometry.icp(v + 100, v, f, trim=0.01)


def test_pruned_point_to_surface_equals_brute_force():
    v, f = icosphere()
    pts = rng.normal(size=(500, 3)) * 60
    a, b, c = (torch.from_numpy(v[f[:, k]]) for k in range(3))
    q = torch.from_numpy(pts)[:, None]
    brute = (geometry._closest_on_triangles(q, a[None], b[None], c[None]) - q).norm(dim=-1).amin(dim=1)
    assert torch.allclose(geometry.point_to_surface(pts, v, f), brute, atol=1e-12)


def test_apd_is_precise_at_small_angles():
    from scipy.spatial.transform import Rotation
    a = torch.tensor(Rotation.from_euler("y", 0.06, degrees=True).as_matrix(), dtype=torch.float32)
    assert lm.control.rotation_angle(a, torch.eye(3)).item() == pytest.approx(0.06, rel=1e-3)


# speech --------------------------------------------------------------------------------------------------

def test_sync_rejects_stereo_and_negative_shift():
    with pytest.raises(ValueError, match="mono"):
        speech.sync(torch.rand(40, 224, 224, 3), torch.zeros(64000, 2))
    with pytest.raises(ValueError, match="vshift"):
        speech.sync(torch.rand(40, 224, 224, 3), torch.zeros(64000), vshift=-3)


def test_lve_and_fdd_are_batched():
    gt = rng.normal(size=(3, 10, 30, 3))
    pred = gt + rng.normal(0, 0.1, gt.shape)
    lips, upper = np.arange(5), np.arange(10, 20)
    batched = speech.lip_vertex_error(pred, gt, lips)
    assert batched.shape == (3,)
    assert batched[1].item() == pytest.approx(speech.lip_vertex_error(pred[1], gt[1], lips).item())
    tmpl = gt[0, 0]
    one = speech.fdd(pred[2], gt[2], tmpl, upper).item()
    assert speech.fdd(pred, gt, tmpl, upper)[2].item() == pytest.approx(one)


# realism, identity ---------------------------------------------------------------------------------------

def test_features_accept_mixed_sizes_single_images_and_small_batches():
    needs_weights("inception-fid")
    ims = [torch.rand(64, 48, 3), torch.rand(80, 80, 3), torch.rand(40, 60, 3)]
    f = realism.features(ims, batch_size=2)
    assert f.shape == (3, 2048)
    assert torch.allclose(realism.features(ims[1]), f[1:2], atol=1e-10)
    with pytest.raises(ValueError, match="at least 2"):
        realism.frechet_distance(f[:1], f)


def test_csim_broadcasts_one_reference():
    e = torch.nn.functional.normalize(torch.randn(4, 16, dtype=torch.float64), dim=-1)
    assert lm.identity.csim(e, e[0]).shape == (4,)


def test_embed_finds_its_own_keypoints():
    needs_weights("arcface-buffalo-l", "mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    if not Path(INSTA).exists():
        pytest.skip("INSTA frames not on this machine")
    frames = torch.stack([read_rgb(Path(INSTA) / f"{n:05d}.png") for n in (1200, 1206)])
    e = lm.identity.embed(frames)
    assert e.shape == (2, 512) and lm.identity.csim(e[0], e[1]).item() > 0.85


# appearance input checks ---------------------------------------------------------------------------------

def test_clear_errors_for_tiny_inputs():
    with pytest.raises(ValueError, match="at least 31"):
        lm.appearance.lpips(torch.rand(16, 16, 3), torch.rand(16, 16, 3), net="alex")
    with pytest.raises(ValueError, match="sigma"):
        lm.appearance.ssim(torch.rand(16, 16, 3), torch.rand(16, 16, 3), sigma=0)


# reading files -------------------------------------------------------------------------------------------

def test_16_bit_and_palette_images(tmp_path):
    ramp = (np.linspace(0, 65535, 64 * 64).reshape(64, 64)).astype(np.uint16)
    Image.fromarray(ramp).save(tmp_path / "16.png")
    assert read_rgb(tmp_path / "16.png").mean().item() == pytest.approx(0.5, abs=0.01)
    pal = Image.new("P", (4, 4), 1)
    pal.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    pal.info["transparency"] = 1
    pal.save(tmp_path / "p.png", transparency=1)
    assert read_rgb(tmp_path / "p.png", background=0.25)[0, 0].tolist() == pytest.approx([0.25] * 3)


def test_landmark_scheme_inferred_and_meshlab_inactive_points(tmp_path):
    (tmp_path / "l.json").write_text(json.dumps({"frames": {"a.png": [[1.0, 2.0]] * 68}}))
    assert read_landmarks(tmp_path / "l.json")[0] == "68"
    (tmp_path / "p.pp").write_text('<PickedPoints><point x="1" y="2" z="3" active="1"/>'
                                   '<point x="9" y="9" z="9" active="0"/></PickedPoints>')
    assert read_points(tmp_path / "p.pp").tolist() == [[1.0, 2.0, 3.0]]
    (tmp_path / "m.obj").write_text("v\t0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    v, f = read_obj(tmp_path / "m.obj")
    assert v.shape == (3, 3) and f.tolist() == [[0, 1, 2]]


def test_normalised_landmarks_are_rejected():
    with pytest.raises(ValueError, match="normalised"):
        lm.regions.from_landmarks(np.full((68, 2), 0.5), 64, 64, scheme="68")


# reports and protocols -----------------------------------------------------------------------------------

class _Toy(Protocol):
    name, version = "toy", 1
    metrics = {"m": "lower"}
    defaults = {"bg": 0.0, "flag": False}

    def score(self, s):
        if s.get("boom"):
            raise ValueError("bad sample")
        return {"m": s["v"]}


def test_params_are_type_checked_and_normalised():
    assert _Toy(bg=0).hash == _Toy(bg=0.0).hash == _Toy().hash
    with pytest.raises(TypeError, match="flag must be bool"):
        _Toy(flag="yes")


def test_hash_covers_the_metric_set():
    a, b = protocols.get("paired-images")(), protocols.get("paired-images")(with_regions=True)
    assert a.hash != b.hash


def test_end_runs_when_scoring_fails_and_errors_name_the_sample():
    closed = []

    class Tracked(_Toy):
        def end(self):
            closed.append(True)

    with pytest.raises(ValueError, match="s2: bad sample"):
        Tracked().evaluate([("s1", {"v": 1.0}), ("s2", {"boom": True})], "m")
    assert closed == [True]


def test_report_json_is_valid_and_latex_is_escaped(tmp_path):
    r = _Toy().evaluate([("a", {"v": 1.0}), ("b", {"v": 2.0})], "rgb_r & co")
    r.aggregate["x"] = float("inf")
    r.save(tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["aggregate"]["x"] is None  # strict JSON parses it
    tex = lm.table([r], fmt="latex")
    assert r"rgb\_r \& co" in tex


def test_compare_explains_missing_and_set_level_metrics():
    r = _Toy().evaluate([("a", {"v": 1.0}), ("b", {"v": 2.0})], "m")
    r.aggregate["fid"] = 3.0
    with pytest.raises(ValueError, match="set-level"):
        lm.compare(r, r, "fid")
    with pytest.raises(ValueError, match="not in the report"):
        lm.compare(r, r, "nope")


def _wav(path, seconds=1.0):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * seconds), np.int16).tobytes())


def test_talking_video_rebuilds_metrics_and_requires_every_clip(tmp_path):
    for d in ("renders/c", "gt/c", "audio"):
        (tmp_path / d).mkdir(parents=True)
    for d in ("renders/c", "gt/c"):
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / d / "0.png")
    _wav(tmp_path / "audio" / "c.wav")
    p = protocols.get("talking-video")()
    p.samples(tmp_path / "renders", tmp_path / "audio", tmp_path / "gt")
    assert "lmd" in p.metrics
    p.samples(tmp_path / "renders", tmp_path / "audio")
    assert "lmd" not in p.metrics and not p.set_metrics
    _wav(tmp_path / "audio" / "extra.wav")
    with pytest.raises(FileNotFoundError, match="no renders"):
        p.samples(tmp_path / "renders", tmp_path / "audio")


# CLI -----------------------------------------------------------------------------------------------------

def test_cli_user_errors_are_one_line(tmp_path, capsys):
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        cli.main(["eval", "paired-images", "--renders", "x", "--gt", "y", "--method", "m", "--out", "o.json",
                  "--set", "lpips_net"])
    with pytest.raises(SystemExit, match="needs --gt"):
        cli.main(["eval", "paired-images", "--renders", "x", "--method", "m", "--out", "o.json"])
    with pytest.raises(SystemExit, match="control must be bool"):
        cli.main(["eval", "paired-images", "--renders", "x", "--gt", "y", "--method", "m", "--out", "o.json",
                  "--set", "control=yes"])


def test_cli_compare_gives_no_verdict_on_a_tie(tmp_path, capsys):
    r = _Toy().evaluate([("a", {"v": 1.0}), ("b", {"v": 2.0}), ("c", {"v": 3.0})], "m")
    r.save(tmp_path / "a.json")
    r.save(tmp_path / "b.json")
    cli.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")])
    assert "no significant difference" in capsys.readouterr().out


def test_cli_protocols_and_weights_fetch_from_file(tmp_path, monkeypatch, capsys):
    cli.main(["protocols"])
    assert "scan-to-mesh-v1" in capsys.readouterr().out
    monkeypatch.setenv("LIKENESS_METRICS_HOME", str(tmp_path / "cache"))
    src = tmp_path / "w.bin"
    src.write_bytes(b"weights")
    from likeness_metrics import weights
    reg = {"w": weights.Weight("w", "https://example.invalid/w.bin", licence="t", licence_url="-", commercial=True,
                               used_by="t")}
    monkeypatch.setattr(weights, "REGISTRY", reg)
    cli.main(["weights", "fetch", "w", "--accept-licence", "--allow-unpinned", "--from", str(src)])
    assert "unpinned; sha256" in capsys.readouterr().out


def test_cli_eval_creates_the_output_folder(tmp_path):
    image = Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
    for d in ("gt", "ren"):
        (tmp_path / d).mkdir()
        image.save(tmp_path / d / "0.png")
    needs_weights("alexnet", "lpips-alex")
    out = tmp_path / "deep" / "nested" / "r.json"
    cli.main(["eval", "paired-images", "--renders", str(tmp_path / "ren"), "--gt", str(tmp_path / "gt"),
              "--method", "m", "--out", str(out), "--set", "region_erode_px=0"])
    assert Report.load(out).samples["psnr"][0] == 100  # identical image: capped, not infinite


def test_efficiency_input_checks(tmp_path):
    with pytest.raises(ValueError):
        lm.efficiency.time_fn(lambda: None, iters=0)
    with pytest.raises(FileNotFoundError):
        lm.efficiency.size_on_disk(tmp_path / "missing")


def test_param_coercion_accepts_rgb_numpy_scalars_and_optional_numbers():
    p = protocols.get("paired-images")(background=(1, 1, 1))
    assert p.params["background"] == [1.0, 1.0, 1.0]
    g = protocols.get("scan-to-mesh")
    assert g(unit_scale=np.float32(1000)).params["unit_scale"] == 1000.0
    assert g(trim=5).hash == g(trim=5.0).hash
    with pytest.raises(TypeError):
        g(trim="x")


def test_sample_errors_keep_unusual_exception_types():
    class Odd(_Toy):
        def score(self, s):
            json.loads("{bad")

    with pytest.raises(json.JSONDecodeError):
        Odd().evaluate([("a", {})], "m")
