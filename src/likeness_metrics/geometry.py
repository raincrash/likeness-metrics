"""3D geometry: similarity alignment and point-set distances. Points are ``(..., N, 3)``, usually in millimetres.

Nearest neighbours and point-to-surface distances are exact (chunked to bound memory; surfaces pruned with
bounding spheres).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ._tensor import astensor, indices, pair

_PAIRS_PER_CHUNK = 1 << 24  # distance-matrix entries computed at a time


@dataclass(frozen=True)
class Similarity:
    """``x -> scale * R x + t``, batched over leading dimensions."""

    scale: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor

    def apply(self, x) -> torch.Tensor:
        x = astensor(x, device=self.rotation.device, dtype=self.rotation.dtype)
        return self.scale[..., None, None] * x @ self.rotation.mT + self.translation[..., None, :]

    def then(self, other: Similarity) -> Similarity:
        """This transform followed by ``other``."""
        return Similarity(other.scale * self.scale, other.rotation @ self.rotation,
                          other.scale[..., None] * (other.rotation @ self.translation[..., None])[..., 0]
                          + other.translation)


def umeyama(src, dst, *, scale: bool = True) -> Similarity:
    """Least-squares similarity (or rigid, with ``scale=False``) taking ``src`` onto corresponding ``dst``.

    Umeyama 1991, with the reflection fix, so ``rotation`` is always a proper rotation. ``src``, ``dst``:
    ``(..., N, D)``. The D x D decomposition runs on the CPU (MPS has no SVD); the rest stays on the device.
    """
    s, d = pair(src, dst)
    if s.ndim < 2:
        raise ValueError(f"points must be (..., N, D), got {tuple(s.shape)}")
    mu_s, mu_d = s.mean(dim=-2), d.mean(dim=-2)
    xs, xd = s - mu_s[..., None, :], d - mu_d[..., None, :]
    if (xs.pow(2).sum(dim=(-2, -1)) == 0).any():
        raise ValueError("umeyama needs source points that are not all coincident")
    cov = xd.mT @ xs / s.shape[-2]
    u, sv, vt = (t.to(s.device) for t in torch.linalg.svd(cov.cpu()))
    fix = torch.ones_like(sv)
    fix[..., -1] = torch.sign(torch.linalg.det(u.cpu()) * torch.linalg.det(vt.cpu())).to(s.device)
    r = (u * fix[..., None, :]) @ vt
    if scale:
        c = (sv * fix).sum(dim=-1) / xs.pow(2).sum(dim=-1).mean(dim=-1)
    else:
        c = torch.ones(s.shape[:-2], device=s.device, dtype=s.dtype)
    t = mu_d - c[..., None] * (r @ mu_s[..., None])[..., 0]
    return Similarity(c, r, t)


def _points(x, device=None, dtype=None) -> torch.Tensor:
    p = astensor(x, device=device, dtype=dtype)
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError(f"expected a non-empty point set (N, D), got {tuple(p.shape)}; batch with a loop")
    if not torch.isfinite(p).all():
        raise ValueError("points contain NaN or infinite values")
    return p


def nearest_distances(a, b) -> torch.Tensor:
    """For every point of ``a`` ``(N, 3)``, the Euclidean distance to the nearest point of ``b`` ``(M, 3)``."""
    a = _points(a)
    b = _points(b, device=a.device, dtype=a.dtype)
    rows = max(1, _PAIRS_PER_CHUNK // max(b.shape[0], 1))
    return torch.cat([
        torch.cdist(a[i:i + rows], b, compute_mode="donot_use_mm_for_euclid_dist").amin(dim=-1)
        for i in range(0, a.shape[0], rows)
    ])


def chamfer(a, b, *, squared: bool = False) -> torch.Tensor:
    """``mean(d(a -> b)) + mean(d(b -> a))``, the sum of both directions' mean nearest distance.

    ``squared=True`` uses squared distances and equals PyTorch3D's ``chamfer_distance`` with default reductions.
    """
    ab, ba = nearest_distances(a, b), nearest_distances(b, a)
    if squared:
        ab, ba = ab**2, ba**2
    return ab.mean() + ba.mean()


def fscore(pred, gt, threshold: float) -> dict[str, torch.Tensor]:
    """Precision (pred points within ``threshold`` of gt), recall (the reverse) and their harmonic mean.

    As in Tanks and Temples (Knapitsch et al. 2017).
    """
    ab, ba = nearest_distances(pred, gt), nearest_distances(gt, pred)
    p, r = (ab <= threshold).to(ab.dtype).mean(), (ba <= threshold).to(ba.dtype).mean()
    f = torch.where(p + r > 0, 2 * p * r / (p + r), torch.zeros_like(p))
    return {"precision": p, "recall": r, "fscore": f}


# ---------------------------------------------------------------------------------------------------------
# Surfaces: point-to-triangle distance, ICP, normals


def _closest_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Closest points on triangles (a, b, c) to points p, all ``(..., 3)`` broadcast (Ericson, Real-Time
    Collision Detection, 5.1.5: Voronoi regions of vertices, edges and face)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    tiny = torch.finfo(p.dtype).tiny

    def div(n, d):
        return n / torch.where(d.abs() > tiny, d, torch.full_like(d, tiny))

    denom = va + vb + vc
    v_face, w_face = div(vb, denom), div(vc, denom)
    out = a + v_face[..., None] * ab + w_face[..., None] * ac  # inside the face
    # edges (checked before vertices, so vertex regions win where they overlap)
    w_bc = div(d4 - d3, (d4 - d3) + (d5 - d6))
    on_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    out = torch.where(on_bc[..., None], b + w_bc[..., None] * (c - b), out)
    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out = torch.where(on_ac[..., None], a + div(d2, d2 - d6)[..., None] * ac, out)
    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out = torch.where(on_ab[..., None], a + div(d1, d1 - d3)[..., None] * ab, out)
    out = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c, out)
    out = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b, out)
    out = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a, out)
    return out


def closest_points_on_mesh(points, vertices, faces, *, return_faces: bool = False):
    """For each point ``(N, 3)``, the closest point on the triangle mesh ``(V, 3)``, ``(F, 3)`` and its distance
    (and, with ``return_faces``, the index of the triangle it lies on).

    Exact. Each point's nearest vertex bounds its distance from above, so only triangles whose bounding sphere
    comes closer than that bound get the exact point-triangle test; that is a few dozen per point on typical
    meshes instead of all of them. Returns ``(closest (N, 3), distance (N,))``.
    """
    p = _points(points)
    v = astensor(vertices, device=p.device, dtype=p.dtype)
    f = indices(faces, p.device)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    centre = (a + b + c) / 3
    radius = torch.stack([(x - centre).norm(dim=-1) for x in (a, b, c)]).amax(dim=0)
    used = torch.unique(f)  # vertices on some triangle: their distance is a valid upper bound
    rows = max(1, _PAIRS_PER_CHUNK // max(f.shape[0], 1))
    best_pt, best_d, best_f = [], [], []
    for i in range(0, p.shape[0], rows):
        q = p[i:i + rows]
        upper = torch.cdist(q, v[used], compute_mode="donot_use_mm_for_euclid_dist").amin(dim=1)
        lower = torch.cdist(q, centre, compute_mode="donot_use_mm_for_euclid_dist") - radius
        pi, fi = torch.nonzero(lower <= upper[:, None] * (1 + 1e-9) + 1e-12, as_tuple=True)
        cand = _closest_on_triangles(q[pi], a[fi], b[fi], c[fi])
        d = (cand - q[pi]).pow(2).sum(-1)
        dmin = torch.full((len(q),), float("inf"), dtype=p.dtype, device=p.device).scatter_reduce(
            0, pi, d, reduce="amin")
        pair_idx = torch.arange(len(pi), device=p.device)
        first = torch.full((len(q),), len(pi), dtype=torch.long, device=p.device).scatter_reduce(
            0, pi, torch.where(d == dmin[pi], pair_idx, len(pi)), reduce="amin")
        best_pt.append(cand[first])
        best_d.append(dmin.sqrt())
        best_f.append(fi[first])
    out = torch.cat(best_pt), torch.cat(best_d)
    return (*out, torch.cat(best_f)) if return_faces else out


def point_to_surface(points, vertices, faces) -> torch.Tensor:
    """Distance from each point ``(N, 3)`` to the nearest point on a triangle mesh: ``(N,)``."""
    return closest_points_on_mesh(points, vertices, faces)[1]


def icp(source, target_vertices, target_faces=None, *, init: Similarity | None = None, scale: bool = False,
        iterations: int = 50, tolerance: float = 1e-8, trim: float | None = None) -> Similarity:
    """Iterative closest point: the transform taking ``source`` points ``(N, 3)`` onto a target surface.

    With ``target_faces``, correspondences are the closest points on the mesh and each step is point-to-plane
    (Chen and Medioni 1992): a linearised rigid (or, with ``scale``, similarity) update minimising the distance
    along the surface normal, which converges in tens of iterations where point-to-point needs hundreds. Without
    faces, nearest target vertices and ``umeyama`` steps. ``trim``: ignore correspondences farther than this
    (outlier scan points). Stops when the mean distance changes by less than ``tolerance``.
    """
    src = astensor(source)
    tv = astensor(target_vertices, device=src.device, dtype=src.dtype)
    t = init or Similarity(torch.ones((), dtype=src.dtype, device=src.device),
                           torch.eye(3, dtype=src.dtype, device=src.device),
                           torch.zeros(3, dtype=src.dtype, device=src.device))
    if target_faces is not None:
        fv = indices(target_faces, src.device)
        face_n = torch.linalg.cross(tv[fv[:, 1]] - tv[fv[:, 0]], tv[fv[:, 2]] - tv[fv[:, 0]])
        face_n = face_n / torch.linalg.vector_norm(face_n, dim=-1, keepdim=True).clamp(min=1e-30)
    prev = None
    for _ in range(iterations):
        moved = t.apply(src)
        if target_faces is None:
            rows = max(1, _PAIRS_PER_CHUNK // max(tv.shape[0], 1))
            mins = [torch.cdist(moved[i:i + rows], tv).min(dim=1) for i in range(0, moved.shape[0], rows)]
            d = torch.cat([m.values for m in mins])
            match = tv[torch.cat([m.indices for m in mins])]
            keep = _trimmed(d, trim)
            step = umeyama(moved[keep], match[keep], scale=scale)
        else:
            match, d, fi = closest_points_on_mesh(moved, tv, target_faces, return_faces=True)
            keep = _trimmed(d, trim)
            step = _point_to_plane_step(moved[keep], match[keep], face_n[fi[keep]], scale)
        t = t.then(step)
        err = d[keep].mean().item()
        if prev is not None and abs(prev - err) < tolerance:
            break
        prev = err
    return t


def _point_to_plane_step(p: torch.Tensor, q: torch.Tensor, n: torch.Tensor, scale: bool) -> Similarity:
    """One linearised point-to-plane update: minimise sum(((1 + ds)(p + w x p) + t - q) . n)^2 over w, t (and
    ds), then turn ``w`` into an exact rotation (Rodrigues)."""
    cols = [torch.linalg.cross(p, n), n] + ([(p * n).sum(-1, keepdim=True)] if scale else [])
    a = torch.cat(cols, dim=1)
    x = torch.linalg.lstsq(a, ((q - p) * n).sum(-1, keepdim=True)).solution[:, 0]
    w, t = x[:3], x[3:6]
    ds = x[6] if scale else torch.zeros((), dtype=p.dtype, device=p.device)
    theta = torch.linalg.vector_norm(w)
    k = torch.zeros(3, 3, dtype=p.dtype, device=p.device)
    if theta > 0:
        u = w / theta
        k = torch.stack([torch.stack([0 * u[0], -u[2], u[1]]), torch.stack([u[2], 0 * u[0], -u[0]]),
                         torch.stack([-u[1], u[0], 0 * u[0]])])
    r = torch.eye(3, dtype=p.dtype, device=p.device) + torch.sin(theta) * k + (1 - torch.cos(theta)) * (k @ k)
    return Similarity(1 + ds, r, t)


def _trimmed(d: torch.Tensor, trim: float | None) -> torch.Tensor:
    keep = d <= trim if trim is not None else torch.ones_like(d, dtype=torch.bool)
    if keep.sum() < 3:
        raise ValueError(f"ICP: only {int(keep.sum())} correspondences within trim={trim}; raise trim")
    return keep


def invert(t: Similarity) -> Similarity:
    """The inverse similarity (batched)."""
    r = t.rotation.mT
    return Similarity(1 / t.scale, r, -(r @ t.translation[..., None])[..., 0] / t.scale[..., None])


def vertex_normals(vertices, faces) -> torch.Tensor:
    """Area-weighted unit vertex normals ``(V, 3)`` of a triangle mesh."""
    v = astensor(vertices)
    f = indices(faces, v.device)
    n = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = torch.zeros_like(v).index_add_(0, f.reshape(-1), n.repeat_interleave(3, dim=0))
    return out / torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp(min=1e-12)


def normal_consistency(a_points, a_normals, b_points, b_normals) -> torch.Tensor:
    """Mean ``|cos|`` between each point's normal and its nearest neighbour's in the other set, averaged over
    both directions (Occupancy Networks' definition). 1 is perfect; orientation-agnostic."""
    pa, pb = astensor(a_points), astensor(b_points)
    na, nb = astensor(a_normals, device=pa.device), astensor(b_normals, device=pa.device)

    def one(p, n, q, m):
        j = torch.cat([torch.cdist(p[i:i + 4096], q).argmin(dim=1) for i in range(0, len(p), 4096)])
        return F.cosine_similarity(n, m[j], dim=-1).abs().mean()

    return (one(pa, na, pb, nb) + one(pb, nb, pa, na)) / 2


def vertex_to_vertex(pred, gt) -> torch.Tensor:
    """Mean distance between corresponding vertices ``(..., V, 3)`` (same topology): one value per sample."""
    p, g = pair(pred, gt)
    return torch.linalg.vector_norm(p - g, dim=-1).mean(dim=-1)


def distance_stats(d: torch.Tensor) -> dict[str, float]:
    """Median, mean and (population) standard deviation of distances, as NoW reports them."""
    return {"median": d.median().item(), "mean": d.mean().item(), "std": d.std(unbiased=False).item()}


@dataclass(frozen=True)
class ScanError:
    """Distances from scan points to the aligned prediction, and the alignment used."""

    distances: torch.Tensor
    transform: Similarity  # prediction -> scan

    @property
    def stats(self) -> dict[str, float]:
        return distance_stats(self.distances)


def scan_to_mesh(scan, mesh_vertices, mesh_faces, scan_landmarks, mesh_landmarks, *, icp_iterations: int = 50,
                 icp_scale: bool = True, trim: float | None = None) -> ScanError:
    """NoW-style reconstruction error: align the predicted mesh to the scan, then measure scan-to-mesh distance.

    1. Similarity from the predicted mesh's landmarks onto the scan's (``umeyama``), as NoW's landmark init.
    2. ICP refinement minimising point-to-surface distance from scan points to the transformed mesh
       (similarity, as NoW optimises scale too, unless ``icp_scale=False``).
    3. Distance from every scan point to the aligned mesh surface (NoW reports median, mean, std in mm).

    Scans are expected already cropped to the evaluated region, as NoW's are.
    """
    s = astensor(scan)
    mv = astensor(mesh_vertices, device=s.device, dtype=s.dtype)
    init = umeyama(astensor(mesh_landmarks, device=s.device, dtype=s.dtype),
                   astensor(scan_landmarks, device=s.device, dtype=s.dtype))
    # ICP moves the scan onto the mesh (the scan is the point set), so start from the inverse of the init
    back = icp(s, init.apply(mv), mesh_faces, scale=icp_scale, iterations=icp_iterations, trim=trim)
    fwd = invert(back)
    aligned = fwd.apply(init.apply(mv))
    total = init.then(fwd)
    return ScanError(point_to_surface(s, aligned, mesh_faces), total)


def scan_region_errors(scan, regions, mesh_vertices, mesh_faces, scan_landmarks, mesh_landmarks, *,
                       realign: bool = True, icp_iterations: int = 30) -> dict[int, dict[str, float]]:
    """Per-region scan-to-mesh error, in the spirit of REALY (Chai et al. 2022): ``regions`` labels each scan
    point with an integer region (nose, mouth, forehead, cheek ... ; negative: unused). After the global
    NoW-style alignment, each region is optionally re-aligned on its own (rigid point-to-plane ICP on that
    region's points, so one region's error isn't inflated by another's misfit) and its distances summarised.

    REALY's own protocol differs in detail (its region definitions on its topology, its alignment and its
    normalised error); agreement with it is not verified.
    """
    s = astensor(scan)
    labels = indices(regions, s.device)
    base = scan_to_mesh(s, mesh_vertices, mesh_faces, scan_landmarks, mesh_landmarks,
                        icp_iterations=icp_iterations)
    mv = base.transform.apply(astensor(mesh_vertices, device=s.device, dtype=s.dtype))
    out = {}
    for r in sorted(set(labels.tolist()) - {x for x in labels.tolist() if x < 0}):
        pts = s[labels == r]
        if realign:
            t = icp(pts, mv, mesh_faces, iterations=icp_iterations)
            d = point_to_surface(t.apply(pts), mv, mesh_faces)
        else:
            d = base.distances[labels == r]
        out[r] = distance_stats(d) | {"points": int(len(d))}
    return out


# ---------------------------------------------------------------------------------------------------------
# Depth, normals and multi-view consistency


def _masked(x, mask):
    if mask is None:
        return x.flatten()
    out = x[astensor(mask, device=x.device, dtype=torch.bool)]
    if out.numel() == 0:
        raise ValueError("the mask is empty")
    return out


def depth_errors(pred, gt, mask=None, *, align: str = "none") -> dict[str, torch.Tensor]:
    """AbsRel, RMSE, log10 and the delta < 1.25^k accuracies of a depth map ``(H, W)`` over valid pixels.

    ``align``: ``"none"`` (metric depth), ``"scale"`` (median scaling) or ``"scale_shift"`` (least squares
    ``s * pred + t``, as MiDaS-style relative depth is evaluated). Pixels with ``gt <= 0`` are invalid.
    """
    p, g = pair(pred, gt)
    valid = g > 0
    if mask is not None:
        valid = valid & astensor(mask, device=p.device, dtype=torch.bool)
    p, g = p[valid], g[valid]
    if p.numel() == 0:
        raise ValueError("no valid depth pixels")
    if align == "scale":
        p = p * (g.median() / p.median())
    elif align == "scale_shift":
        a = torch.stack([p, torch.ones_like(p)], dim=1)
        s, t = torch.linalg.lstsq(a, g[:, None]).solution[:, 0]
        p = s * p + t
    elif align != "none":
        raise ValueError(f"align must be 'none', 'scale' or 'scale_shift', not {align!r}")
    p = p.clamp(min=torch.finfo(p.dtype).tiny)
    ratio = torch.maximum(p / g, g / p)
    return {
        "abs_rel": ((p - g).abs() / g).mean(), "rmse": (p - g).pow(2).mean().sqrt(),
        "log10": (p.log10() - g.log10()).abs().mean(),
        "delta1": (ratio < 1.25).to(p.dtype).mean(), "delta2": (ratio < 1.25**2).to(p.dtype).mean(),
        "delta3": (ratio < 1.25**3).to(p.dtype).mean(),
    }


def normal_errors(pred, gt, mask=None) -> dict[str, torch.Tensor]:
    """Angular error in degrees between normal maps ``(H, W, 3)`` (normalised here): mean, median and the share
    of pixels within 11.25, 22.5 and 30 degrees."""
    p, g = pair(pred, gt)
    cos = F.cosine_similarity(p, g, dim=-1).clamp(-1, 1)
    ang = _masked(torch.rad2deg(torch.acos(cos)), mask)
    frac = lambda x: x.to(ang.dtype).mean()  # noqa: E731
    return {"mean": ang.mean(), "median": ang.median(), "within_11.25": frac(ang < 11.25),
            "within_22.5": frac(ang < 22.5), "within_30": frac(ang < 30)}


def reproject(image_b, depth_a, k_a, k_b, a_to_b, depth_b=None, *, depth_tolerance: float = 0.01):
    """Warp view B's image into view A using A's depth: for each pixel of A, unproject with ``depth_a`` and
    intrinsics ``k_a`` (3 x 3), move to B with ``a_to_b`` (4 x 4, camera A -> camera B), project with ``k_b``
    and sample ``image_b`` ``(H_b, W_b, C)``. Returns ``(warped (H_a, W_a, C), valid (H_a, W_a))``: valid where
    the point lands inside B, in front of it, and (when ``depth_b`` is given) is not occluded in B, within a
    relative ``depth_tolerance``. Depth is z-depth along the camera axis; pixel centres at integer + 0.5."""
    img = astensor(image_b)
    da = astensor(depth_a, device=img.device)
    ka, kb = astensor(k_a, device=img.device), astensor(k_b, device=img.device)
    m = astensor(a_to_b, device=img.device)
    h, w = da.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=img.device, dtype=da.dtype) + 0.5,
                            torch.arange(w, device=img.device, dtype=da.dtype) + 0.5, indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1)
    cam_a = (pix @ torch.linalg.inv(ka).mT) * da[..., None]
    cam_b = cam_a @ m[:3, :3].mT + m[:3, 3]
    z = cam_b[..., 2]
    uv = (cam_b @ kb.mT)[..., :2] / z[..., None].clamp(min=1e-12)
    hb, wb = img.shape[:2]
    grid = torch.stack([2 * uv[..., 0] / wb - 1, 2 * uv[..., 1] / hb - 1], dim=-1)

    def sample(x):
        return F.grid_sample(x.permute(2, 0, 1)[None], grid[None].to(x.dtype), mode="bilinear",
                             padding_mode="zeros", align_corners=False)[0].permute(1, 2, 0)

    valid = (da > 0) & (z > 0) & (uv[..., 0] >= 0) & (uv[..., 0] < wb) & (uv[..., 1] >= 0) & (uv[..., 1] < hb)
    if depth_b is not None:
        db = sample(astensor(depth_b, device=img.device)[..., None])[..., 0]
        valid = valid & ((db - z).abs() <= depth_tolerance * z)
    return sample(img), valid


def multiview_consistency(image_a, image_b, depth_a, k_a, k_b, a_to_b, depth_b=None, mask=None,
                          *, depth_tolerance: float = 0.01) -> dict[str, torch.Tensor]:
    """How well two renders of the same moment agree once view B is warped into view A with the avatar's own
    depth: masked L1 and PSNR over the pixels both views see. Needs no ground truth: it tests whether the
    avatar is one consistent 3D object rather than view-dependent 2D guesses."""
    from .appearance import psnr  # noqa: PLC0415

    a = astensor(image_a)
    warped, valid = reproject(image_b, depth_a, k_a, k_b, a_to_b, depth_b, depth_tolerance=depth_tolerance)
    if mask is not None:
        valid = valid & astensor(mask, device=a.device, dtype=torch.bool)
    if not valid.any():
        raise ValueError("the views share no visible pixels")
    return {"l1": (a - warped).abs()[valid].mean(), "psnr": psnr(a, warped, valid),
            "coverage": valid.to(a.dtype).mean()}
