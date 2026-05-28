import math

import numpy as np
import pytest
import torch
from conftest import icosphere, write_obj
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from likeness_metrics import geometry

rng = np.random.default_rng(0)


def test_umeyama_recovers_similarity(device):
    src = rng.normal(size=(50, 3))
    r = Rotation.from_euler("xyz", [20, -35, 60], degrees=True).as_matrix()
    dst = 1.7 * src @ r.T + [1, 2, 3]
    dt = torch.float32 if device.type == "mps" else torch.float64
    t = geometry.umeyama(torch.tensor(src, dtype=dt, device=device), torch.tensor(dst, dtype=dt, device=device))
    atol = 1e-4 if device.type == "mps" else 1e-10
    assert t.scale.item() == pytest.approx(1.7, abs=atol)
    np.testing.assert_allclose(t.rotation.cpu().double().numpy(), r, atol=atol)
    np.testing.assert_allclose(t.apply(src).cpu().double().numpy(), dst, atol=atol * 10)


def test_umeyama_batched_and_never_reflects():
    src = rng.normal(size=(4, 30, 3))
    t = geometry.umeyama(src, src * [1, 1, -1], scale=False)
    assert t.rotation.shape == (4, 3, 3)
    np.testing.assert_allclose(torch.linalg.det(t.rotation).numpy(), 1.0)
    assert (t.scale == 1).all()


def test_nearest_distances_match_kdtree(device):
    a, b = rng.normal(size=(500, 3)), rng.normal(size=(800, 3))
    want = cKDTree(b).query(a)[0]
    dt = torch.float32 if device.type == "mps" else torch.float64
    got = geometry.nearest_distances(torch.tensor(a, dtype=dt, device=device), torch.tensor(b, dtype=dt))
    np.testing.assert_allclose(got.cpu().double().numpy(), want, atol=1e-5 if device.type == "mps" else 1e-12)


def test_chamfer_and_fscore():
    a = rng.normal(size=(200, 3))
    assert geometry.chamfer(a, a).item() == 0.0
    b = a + [0.1, 0, 0]
    assert geometry.chamfer(a, b).item() <= 0.2 + 1e-12
    assert geometry.chamfer(a, b, squared=True).item() <= 0.02 + 1e-12
    f = geometry.fscore(a, b, threshold=0.1 + 1e-9)
    assert {k: v.item() for k, v in f.items()} == {"precision": 1.0, "recall": 1.0, "fscore": 1.0}
    assert geometry.fscore(a, a + 10, threshold=1)["fscore"].item() == 0.0


def _segment(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(p - (a + t * (b - a)))


def _reference_distance(p, a, b, c):
    """Independent formula: plane projection if it falls inside, else the nearest of the three edges."""
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n)
    q = p - np.dot(p - a, n) * n
    m = np.array([b - a, c - a]).T
    u, v = np.linalg.lstsq(m, q - a, rcond=None)[0]
    if u >= 0 and v >= 0 and u + v <= 1:
        return abs(np.dot(p - a, n))
    return min(_segment(p, a, b), _segment(p, b, c), _segment(p, c, a))


def test_point_to_triangle_matches_reference():
    a, b, c = np.array([0, 0, 0.]), np.array([4, 0, 0.]), np.array([1, 3, 0.])
    pts = rng.uniform(-3, 7, size=(400, 3))
    got = geometry.point_to_surface(pts, np.stack([a, b, c]), [[0, 1, 2]]).numpy()
    want = np.array([_reference_distance(p, a, b, c) for p in pts])
    np.testing.assert_allclose(got, want, atol=1e-10)


def test_point_to_sphere_mesh():
    v, f = icosphere()
    d = rng.normal(size=(300, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pts = d * 60  # 10 mm outside a radius-50 sphere: distance ~10 (mesh is slightly inside the sphere)
    got = geometry.point_to_surface(pts, v, f).numpy()
    assert np.all((got > 9.9) & (got < 10.6))


def test_icp_recovers_rigid_motion():
    v, f = icosphere()
    v = v * [1.0, 0.8, 0.6]  # an ellipsoid, so rotation is observable
    r = Rotation.from_euler("xyz", [4, -3, 5], degrees=True).as_matrix()
    scan = v[::3] @ r.T + [2, -1, 3]
    t = geometry.icp(scan, v, f, iterations=100)
    aligned = t.apply(scan).numpy()
    assert geometry.point_to_surface(aligned, v, f).max().item() < 0.05


def test_scan_to_mesh_now_style():
    v, f = icosphere()
    v = v * [1.0, 0.8, 0.6]
    lm_idx = [0, 1, 2, 3, 4, 5, 6]
    r = Rotation.from_euler("xyz", [20, -30, 10], degrees=True).as_matrix()
    scan_v = 1.1 * v @ r.T + [10, 0, -5]  # the scan, in another frame and scale
    scan = scan_v[::2] + rng.normal(0, 0.2, scan_v[::2].shape)
    noisy_lm = scan_v[lm_idx] + rng.normal(0, 1.0, (7, 3))  # landmarks clicked with ~1 mm error
    e = geometry.scan_to_mesh(scan, v, f, noisy_lm, v[lm_idx])
    assert e.stats["median"] < 0.3 and e.transform.scale.item() == pytest.approx(1.1, abs=0.01)


def test_normals_and_v2v():
    v, f = icosphere()
    n = geometry.vertex_normals(v, f)
    radial = v / np.linalg.norm(v, axis=1, keepdims=True)
    assert (n * torch.from_numpy(radial)).sum(-1).min().item() > 0.99
    assert geometry.normal_consistency(v, n, v, -n).item() == pytest.approx(1)
    assert geometry.vertex_to_vertex(v, v + [3, 4, 0]).item() == pytest.approx(5)


def test_depth_errors():
    gt = rng.uniform(1, 5, size=(20, 20))
    e = geometry.depth_errors(gt * 1.1, gt)
    assert e["abs_rel"].item() == pytest.approx(0.1) and e["delta1"].item() == 1
    rel = geometry.depth_errors(2 * gt + 3, gt, align="scale_shift")
    assert rel["rmse"].item() == pytest.approx(0, abs=1e-9)
    assert geometry.depth_errors(gt * 2, gt, align="scale")["abs_rel"].item() == pytest.approx(0, abs=1e-12)


def test_normal_errors():
    n = np.zeros((4, 4, 3))
    n[..., 2] = 1
    tilt = np.zeros_like(n)
    tilt[..., 0], tilt[..., 2] = math.sin(math.radians(10)), math.cos(math.radians(10))
    e = geometry.normal_errors(tilt, n)
    assert e["mean"].item() == pytest.approx(10) and e["within_11.25"].item() == 1


def test_multiview_consistency_of_a_plane():
    h = w = 64
    k = np.array([[60.0, 0, 32], [0, 60.0, 32], [0, 0, 1]])
    yy, xx = np.mgrid[0:h, 0:w]
    tex = np.stack([np.sin(xx / 3), np.cos(yy / 4), np.sin((xx + yy) / 5)], -1) * 0.5 + 0.5
    depth_a = np.full((h, w), 10.0)  # a fronto-parallel textured plane at z = 10
    # view B: the same camera moved 1 unit right; the plane appears shifted by f * 1 / 10 = 6 px left
    a_to_b = np.eye(4)
    a_to_b[0, 3] = -1.0
    img_b = np.zeros_like(tex)
    img_b[:, :-6] = tex[:, 6:]
    m = geometry.multiview_consistency(tex, img_b, depth_a, k, k, a_to_b)
    assert m["l1"].item() < 1e-9 and 0.85 < m["coverage"].item() < 0.95
    wrong = geometry.multiview_consistency(tex, np.roll(img_b, 3, axis=1), depth_a, k, k, a_to_b)
    assert wrong["l1"].item() > 0.05


def test_scan_to_mesh_protocol(tmp_path):
    from likeness_metrics import Report, cli
    v, f = icosphere()
    v = v * [1.0, 0.8, 0.6]
    lm = [0, 1, 2, 3, 4, 5, 6]
    (tmp_path / "gt").mkdir()
    (tmp_path / "pred").mkdir()
    for i, noise in enumerate([0.5, 2.0]):
        r = Rotation.from_euler("xyz", [10 * i, 5, -8], degrees=True).as_matrix()
        scan_v = v @ r.T + [i, 2, 0]
        write_obj(tmp_path / "gt" / f"s{i}.obj", scan_v + rng.normal(0, noise, v.shape), f)
        pts = "".join(f'<point x="{x}" y="{y}" z="{z}" name="{k}"/>' for k, (x, y, z) in enumerate(scan_v[lm]))
        (tmp_path / "gt" / f"s{i}.pp").write_text(f"<!DOCTYPE PickedPoints><PickedPoints>{pts}</PickedPoints>")
        write_obj(tmp_path / "pred" / f"s{i}.obj", v, f)
        np.save(tmp_path / "pred" / f"s{i}_landmarks.npy", v[lm])
    cli.main(["eval", "scan-to-mesh", "--pred", str(tmp_path / "pred"), "--gt", str(tmp_path / "gt"),
              "--method", "m", "--out", str(tmp_path / "r.json")])
    r = Report.load(tmp_path / "r.json")
    med = r.samples["median"]
    assert med[0] < med[1] and med[0] < 0.6 and set(r.aggregate) == {"median_all", "mean_all", "std_all"}


def test_scan_region_errors():
    v, f = icosphere()
    v = v * [1.0, 0.8, 0.6]
    lm = [0, 1, 2, 3, 4, 5, 6]
    scan = v.copy()
    labels = (v[:, 2] > 0).astype(int)  # region 1: the z > 0 half
    scan[labels == 1] += rng.normal(0, 1.0, scan[labels == 1].shape)  # noisy region
    out = geometry.scan_region_errors(scan, labels, v, f, scan[lm], v[lm])
    assert set(out) == {0, 1} and out[0]["median"] < out[1]["median"]
