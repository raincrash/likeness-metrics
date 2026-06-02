"""Regenerate the README figure and example table from an INSTA subject (frames with alpha).

    uv run python scripts/readme_assets.py <INSTA>/person_0004/images <another person's frame> [figure]
    uv run python scripts/readme_assets.py <INSTA>/person_0004/images tables
    uv run python scripts/readme_assets.py <likeness-capture>/out/final avatar

Writes docs/images/what-it-measures.jpg and prints the example tables; with ``avatar``, scores a
likeness-splat avatar of the same INSTA subject (renders of the 350 held-out frames after 30k and 60k
training steps, from likeness-capture's run) and writes docs/images/avatar-{1,2}.jpg. Needs the vgg16,
lpips-vgg, arcface-buffalo-l, inception-fid, clip-vit-l-14-336, raft-large, auto-avsr-vsr and
mediapipe-face-landmarker weights fetched, and matplotlib for the plots.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import likeness_metrics as lm
from likeness_metrics._io import list_images, read_rgb
from likeness_metrics.judges import arcface
from likeness_metrics.judges.lpips import load as load_lpips
from likeness_metrics.judges.mediapipe import Tracker

ROOT = Path(__file__).resolve().parents[1]
FONT = None
for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if Path(f).exists():
        FONT = f
        break


def font(size: int):
    return ImageFont.truetype(FONT, size) if FONT else ImageFont.load_default()


def to_img(x: torch.Tensor) -> Image.Image:
    return Image.fromarray((x.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8))


def colormap(v: np.ndarray) -> np.ndarray:
    """Values in [0, 1] -> RGB with a perceptual dark-blue -> yellow ramp (viridis-like anchor points)."""
    anchors = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]) / 255
    t = np.clip(v, 0, 1) * (len(anchors) - 1)
    i = np.minimum(t.astype(int), len(anchors) - 2)
    w = (t - i)[..., None]
    return anchors[i] * (1 - w) + anchors[i + 1] * w


def degrade(frames: list[torch.Tensor], how: str) -> list[torch.Tensor]:
    out = []
    for x in frames:
        if how == "blur":
            k = torch.exp(-0.5 * (torch.arange(-4, 5, dtype=x.dtype) / 1.5) ** 2)
            k = k / k.sum()
            y = x.permute(2, 0, 1)[:, None]
            y = F.conv2d(F.pad(y, (4, 4, 4, 4), mode="replicate"), k.view(1, 1, 1, -1))
            y = F.conv2d(y, k.view(1, 1, -1, 1))
            out.append(y[:, 0].permute(1, 2, 0))
        else:  # jpeg, quality 25
            buf = io.BytesIO()
            to_img(x).save(buf, "JPEG", quality=25)
            out.append(torch.from_numpy(np.asarray(Image.open(buf), dtype=np.float64) / 255))
    return out


def example_tables(images: Path) -> None:
    held_out = list_images(images)[-350:][::10]  # 35 of INSTA's held-out frames
    gt = [read_rgb(p) for p in held_out]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "gt").mkdir()
        marks = {}
        with Tracker() as tracker:
            for p, x in zip(held_out, gt, strict=True):
                to_img(x).save(t / "gt" / p.name)
                marks[p.name] = tracker(x).landmarks[:, :2].tolist()
        (t / "landmarks.json").write_text(json.dumps({"scheme": "mediapipe", "frames": marks}))
        for how in ("blur", "jpeg"):
            (t / how).mkdir()
            for p, y in zip(held_out, degrade(gt, how), strict=True):
                to_img(y).save(t / how / p.name)
            subprocess.run(["likeness-metrics", "eval", "paired-images-v1", "--renders", str(t / how), "--gt",
                            str(t / "gt"), "--landmarks", str(t / "landmarks.json"), "--method", how, "--out",
                            str(t / f"{how}.json"), "--set", 'lpips_net="vgg"', "--device", "cpu"],
                           check=True, capture_output=True)
        cols = ["psnr", "ssim", "lpips", "lpips/mouth", "lpips/eyes"]
        for args in (["table", str(t / "blur.json"), str(t / "jpeg.json"), "--metrics", *cols],
                     ["compare", str(t / "blur.json"), str(t / "jpeg.json"), "--metrics", "lpips", "lpips/eyes"]):
            print(subprocess.run(["likeness-metrics", *args], check=True, capture_output=True, text=True).stdout)


def figure(images: Path, other_person: Path) -> None:
    frames = list_images(images)
    a, b, other = read_rgb(frames[1200]), read_rgb(frames[1206]), read_rgb(other_person)
    h, w = a.shape[:2]
    with Tracker() as tracker:
        fa, fb, fo = tracker(a), tracker(b), tracker(other)

    # 1. regions
    masks = lm.regions.from_landmarks(fa.landmarks, h, w, regions=("face", "mouth", "eyes"))
    base = a.clone()
    for name, colour in (("face", (0.2, 0.6, 1.0)), ("mouth", (1.0, 0.35, 0.35)), ("eyes", (1.0, 0.85, 0.2))):
        m = masks[name][..., None].to(base.dtype)
        edge = (lm.regions.grow(masks[name], 2) & ~masks[name])[..., None].to(base.dtype)
        base = base * (1 - 0.25 * m) + torch.tensor(colour, dtype=base.dtype) * 0.25 * m
        base = base * (1 - edge) + torch.tensor(colour, dtype=base.dtype) * edge
    p1 = to_img(base)

    # 2. LPIPS spatial map between two frames 6 apart
    model = load_lpips("vgg", torch.device("cpu"), torch.float64)
    d = model(a.permute(2, 0, 1)[None] * 2 - 1, b.permute(2, 0, 1)[None] * 2 - 1, spatial=True)[0].numpy()
    p2 = Image.fromarray((colormap(d / np.percentile(d, 99.5)) * 255).astype(np.uint8))

    # 3. control: landmarks, head pose axes, gaze
    p3 = to_img(a * 0.55)
    dr = ImageDraw.Draw(p3)
    for x, y in fa.landmarks[:, :2].tolist():
        dr.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(120, 220, 255))
    nose = fa.landmarks[1, :2]
    for axis, colour in ((0, (255, 80, 80)), (1, (80, 255, 120)), (2, (90, 140, 255))):
        r = fa.rotation[:, axis]
        end = nose + torch.tensor([r[0], -r[1]]) * 70
        dr.line([*nose.tolist(), *end.tolist()], fill=colour, width=4)
    g = lm.control.gaze(fa.blendshapes)
    for iris in (468, 473):
        c = fa.landmarks[iris, :2]
        end = c + torch.tensor([-g[0], -g[1]]) * 60  # person's left is image right for a camera facing them
        dr.line([*c.tolist(), *end.tolist()], fill=(255, 220, 60), width=3)
    ctl = lm.control.compare_faces(fa, fb)

    # 4. identity: aligned ArcFace crops and CSIM
    five = torch.stack([f.landmarks[arcface.MEDIAPIPE_FIVE, :2] for f in (fa, fb, fo)])
    crops = arcface.align(torch.stack([a, b, other]), five)
    e = arcface.embed_crops(crops)
    same, diff = lm.identity.csim(e[0], e[1]).item(), lm.identity.csim(e[0], e[2]).item()
    p4 = Image.new("RGB", (w, h), (18, 18, 22))
    size, gap = 150, 16
    d4 = ImageDraw.Draw(p4)
    x0 = (w - 3 * size - 2 * gap) // 2
    for i, crop in enumerate(crops):
        p4.paste(to_img(crop).resize((size, size), Image.LANCZOS), (x0 + i * (size + gap), 110))
    labels = ["reference", "same person", "another person"]
    for i, text in enumerate(labels):
        d4.text((x0 + i * (size + gap) + size / 2, 90), text, font=font(18), fill=(190, 190, 200), anchor="mm")
    for i, v in ((1, same), (2, diff)):
        d4.text((x0 + i * (size + gap) + size / 2, 300), f"CSIM {v:.2f}", font=font(26), fill=(255, 255, 255),
                anchor="mm")
    d4.text((w / 2, 400), "112 x 112 crops aligned on five keypoints", font=font(18), fill=(150, 150, 160),
            anchor="mm")

    titles = [("appearance", "per-region masks from landmarks"), ("appearance", "LPIPS map, frames 6 apart"),
              ("control", f"pose, gaze  |  APD {ctl['apd']:.1f}°  AED {ctl['aed']:.3f}"),
              ("identity", "ArcFace similarity to a reference")]
    pad, head = 12, 74
    sheet = Image.new("RGB", (4 * w + 5 * pad, h + head + pad), (255, 255, 255))
    ds = ImageDraw.Draw(sheet)
    for i, (panel, (mod, text)) in enumerate(zip((p1, p2, p3, p4), titles, strict=True)):
        x = pad + i * (w + pad)
        sheet.paste(panel, (x, head))
        ds.text((x, 10), mod, font=font(28), fill=(20, 20, 20))
        ds.text((x, 44), text, font=font(22), fill=(110, 110, 110))
    out = ROOT / "docs" / "images" / "what-it-measures.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print("wrote", out, sheet.size)


def save_sheet(panels: list[Image.Image], titles: list[tuple[str, str]], name: str) -> None:
    """Panels side by side under a module name and a subtitle, in the style of what-it-measures.jpg."""
    w, h = panels[0].size
    pad, head = 12, 74
    sheet = Image.new("RGB", (len(panels) * w + (len(panels) + 1) * pad, h + head + pad), (255, 255, 255))
    ds = ImageDraw.Draw(sheet)
    for i, (panel, (mod, text)) in enumerate(zip(panels, titles, strict=True)):
        x = pad + i * (w + pad)
        sheet.paste(panel, (x, head))
        ds.text((x, 10), mod, font=font(28), fill=(20, 20, 20))
        ds.text((x, 44), text, font=font(22), fill=(110, 110, 110))
    out = ROOT / "docs" / "images" / name
    sheet.save(out, quality=90)
    print("wrote", out, sheet.size)


def plot_panel(fig, size: int) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=size / fig.get_size_inches()[0], facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt  # noqa: PLC0415
    plt.close(fig)
    return Image.open(buf).convert("RGB").resize((size, size), Image.LANCZOS)


def plot_panel_wh(fig, w: int, h: int) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=w / fig.get_size_inches()[0], facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt  # noqa: PLC0415
    plt.close(fig)
    return Image.open(buf).convert("RGB").resize((w, h), Image.LANCZOS)


def dark(size: int) -> Image.Image:
    return Image.new("RGB", (size, size), (18, 18, 22))


def face_box(landmarks: torch.Tensor, margin: float = 0.15) -> tuple[int, int, int]:
    lo, hi = landmarks[:, :2].min(0).values, landmarks[:, :2].max(0).values
    c, half = (lo + hi) / 2, ((hi - lo).max() / 2 * (1 + margin)).item()
    return int(c[0]), int(c[1]), int(half)


def cut(x: torch.Tensor, box: tuple[int, int, int], size: int) -> Image.Image:
    cx, cy, half = box
    h, w = x.shape[:2]
    y0, x0 = max(cy - half, 0), max(cx - half, 0)
    return to_img(x[y0:min(cy + half, h), x0:min(cx + half, w)]).resize((size, size), Image.LANCZOS)


BG = (18, 18, 22)
BLUE, ORANGE, RED, GREY = (96, 165, 250), (251, 146, 60), (248, 113, 113), (160, 160, 170)


def mpl_dark(fig, axes) -> None:
    fig.set_facecolor(np.array(BG) / 255)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(np.array(BG) / 255)
        ax.tick_params(colors="#a0a0aa", labelsize=9)
        for side in ax.spines.values():
            side.set_color("#55555f")


def label(d: ImageDraw.ImageDraw, xy, text: str, size: int = 17, fill=(190, 190, 200), anchor: str = "mm") -> None:
    d.text(xy, text, font=font(size), fill=fill, anchor=anchor)


def avatar_scores(gt_dir: Path, run_a: Path, run_b: Path, cache: Path) -> dict:
    """Score a real avatar (renders of held-out frames, two training lengths) with this library; cached."""
    if cache.exists():
        return torch.load(cache, weights_only=False)
    from likeness_metrics.judges.mediapipe import BLENDSHAPES  # noqa: PLC0415

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    names = sorted(q.name for q in (run_a / "renders").glob("*.png"))
    load = lambda d: torch.stack([(read_rgb(d / n) * 255).round().to(torch.uint8) for n in names])  # noqa: E731
    G, A, B = load(gt_dir), load(run_a / "renders"), load(run_b / "renders")
    f32 = lambda x: (x.float() / 255)  # noqa: E731
    T, H, W = G.shape[:3]
    nan = torch.full((478, 3), float("nan"), dtype=torch.float64)
    with Tracker() as tr:
        fg = [tr(f32(x).double()) for x in G]
        fa = [tr(f32(x).double()) for x in A]
        fb = [tr(f32(x).double()) for x in B]
    out: dict = {"names": names, "fps": 25.0}
    lg = torch.stack([x.landmarks if x else nan for x in fg])
    la = torch.stack([x.landmarks if x else nan for x in fa])
    lb = torch.stack([x.landmarks if x else nan for x in fb])
    out |= {"lms_g": lg, "lms_a": la, "lms_b": lb}

    # appearance: LPIPS (vgg) maps, averaged over the whole frame and each region of the real frame (the same as
    # appearance.lpips with a mask, which averages this map)
    model = load_lpips("vgg", dev, torch.float32)
    regions = ("face", "mouth", "eyes")
    for tag, R in (("a", A), ("b", B)):
        per = {k: [] for k in ("full", *regions)}
        for s in range(0, T, 10):
            g, r = f32(G[s:s + 10]).to(dev), f32(R[s:s + 10]).to(dev)
            with torch.no_grad():
                m = model(r.permute(0, 3, 1, 2) * 2 - 1, g.permute(0, 3, 1, 2) * 2 - 1, spatial=True).cpu()
            for i in range(len(m)):
                per["full"].append(m[i].mean().item())
                if not torch.isfinite(lg[s + i]).all():
                    for k in regions:
                        per[k].append(float("nan"))
                    continue
                masks = lm.regions.from_landmarks(lg[s + i, :, :2], H, W, regions=regions)
                for k in regions:
                    per[k].append(m[i][masks[k]].mean().item())
        out[f"lpips_{tag}"] = {k: torch.tensor(v, dtype=torch.float64) for k, v in per.items()}
        out[f"psnr_{tag}"] = torch.cat([lm.appearance.psnr(f32(R[s:s + 50]).double(), f32(G[s:s + 50]).double())
                                        for s in range(0, T, 50)])
    w = int(torch.nan_to_num(out["lpips_a"]["mouth"], -1).argmax())
    with torch.no_grad():
        worst_map = model(f32(A[w:w + 1]).to(dev).permute(0, 3, 1, 2) * 2 - 1,
                          f32(G[w:w + 1]).to(dev).permute(0, 3, 1, 2) * 2 - 1, spatial=True)[0].cpu()
    out |= {"worst": w, "worst_map": worst_map}

    # identity: ArcFace similarity of every frame to a photo of the person (a training frame)
    photo = read_rgb(gt_dir / "000500.png")
    with Tracker() as tr:
        kp_photo = tr(photo).landmarks[arcface.MEDIAPIPE_FIVE, :2]
    e_photo = lm.identity.embed(photo[None], kp_photo[None])
    for tag, R, L in (("g", G, lg), ("a", A, la), ("b", B, lb)):
        ok = torch.isfinite(L[:, 0, 0])
        emb = lm.identity.embed(f32(R[ok]).double(), L[ok][:, arcface.MEDIAPIPE_FIVE, :2])
        out[f"csim_{tag}"] = lm.identity.csim(emb, e_photo.expand_as(emb))
        out[f"drift_{tag}"] = lm.identity.drift(emb)
    out["photo"] = photo

    # control: expression, pose and gaze of the avatar against the real frame it should reproduce
    both = [i for i in range(T) if fg[i] and fa[i]]
    bg = torch.stack([fg[i].blendshapes.double() for i in both])
    ba = torch.stack([fa[i].blendshapes.double() for i in both])
    out["control_idx"] = torch.tensor(both)
    out["aed"] = lm.control.expression_distance(ba, bg)
    out["apd"] = lm.control.rotation_angle(torch.stack([fa[i].rotation.double() for i in both]),
                                           torch.stack([fg[i].rotation.double() for i in both]))
    out["agd"] = lm.control.gaze_distance(lm.control.gaze(ba), lm.control.gaze(bg))
    out["bs_g"], out["bs_a"], out["bs_names"] = bg, ba, BLENDSHAPES
    out["rot_g"] = torch.stack([x.rotation.double() if x else nan[:3] for x in fg])
    out["rot_a"] = torch.stack([x.rotation.double() if x else nan[:3] for x in fa])

    # lip sync: does a lip reader see the same speech? The real video against itself a little late, for scale.
    g32, a32 = f32(G), f32(A)
    out["lipscore_a"] = lm.speech.lipscore(a32, g32)
    out["lipscore_b"] = lm.speech.lipscore(f32(B), g32)
    out["lipscore_real_shift"] = lm.speech.lipscore(g32[12:], g32[:-12])
    out["lipscore_real_shift2"] = lm.speech.lipscore(g32[2:], g32[:-2])

    # temporal: flicker (warping error along the real motion), tLP
    out["flicker_g"] = lm.temporal.flicker(g32, device=dev).item()
    out["flicker_a"] = lm.temporal.flicker(a32, reference=g32, device=dev).item()
    out["flicker_b"] = lm.temporal.flicker(f32(B), reference=g32, device=dev).item()
    out["tlp_a"] = lm.temporal.tlp(a32.to(dev), g32.to(dev), net="vgg").item()
    out["tlp_b"] = lm.temporal.tlp(f32(B).to(dev), g32.to(dev), net="vgg").item()

    # realism: each set of frames against real frames of the person (its training frames)
    train = [read_rgb(gt_dir / f"{i:06d}.png") for i in range(0, 1110, 3)]
    ft_i = lm.realism.features(train, device=dev)
    ft_c = lm.realism.features(train, "clip", device=dev)
    for tag, R, L in (("g", G, lg), ("a", A, la), ("b", B, lb)):
        imgs = [f32(x).double() for x in R]
        fi, fc = lm.realism.features(imgs, device=dev), lm.realism.features(imgs, "clip", device=dev)
        out[f"fid_{tag}"] = lm.realism.frechet_distance(ft_i, fi).item()
        out[f"kid_{tag}"] = lm.realism.kernel_inception_distance(ft_i, fi).item()
        out[f"cmmd_{tag}"] = lm.realism.cmmd(ft_c, fc).item()
        crops = [np.asarray(cut(imgs[i], face_box(L[i]), 256), dtype=np.float64) / 255
                 for i in range(0, T, 10) if torch.isfinite(L[i]).all()]
        out[f"cpbd_{tag}"] = lm.realism.cpbd(torch.from_numpy(np.stack(crops)))
    out["G"], out["A"] = G, A
    torch.save(out, cache)
    return out


def avatar_figures(gt_dir: Path, run_a: Path, run_b: Path, cache: Path) -> None:
    """Two sheets: one real avatar evaluated on the frames it never saw, a card per question."""
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    o = avatar_scores(gt_dir, run_a, run_b, cache)
    G, A = o["G"], o["A"]
    T, size = len(G), 512
    t = np.arange(T) / o["fps"]
    img = lambda x: x.double() / 255  # noqa: E731
    lg, la = o["lms_g"], o["lms_a"]
    box = face_box(lg[0])

    # 1. appearance: where the avatar differs from the real frame, and in which frames
    w = o["worst"]
    p1 = dark(size)
    d = ImageDraw.Draw(p1)
    wb = face_box(lg[w], 0.05)
    tile = (size - 4 * 8) // 3
    err = o["worst_map"].numpy()
    err_img = Image.fromarray((colormap(err / np.percentile(err, 99.5)) * 255).astype(np.uint8))
    tiles = [cut(img(G[w]), wb, tile), cut(img(A[w]), wb, tile)]
    cx, cy, hb = wb
    tiles.append(err_img.crop((cx - hb, cy - hb, cx + hb, cy + hb)).resize((tile, tile), Image.LANCZOS))
    for j, (im, text) in enumerate(zip(tiles, ("real", "avatar", "LPIPS map"), strict=True)):
        p1.paste(im, (8 + j * (tile + 8), 34))
        label(d, (8 + j * (tile + 8) + tile / 2, 18), text)
    fig, ax = plt.subplots(figsize=(5.12, 3.0))
    mpl_dark(fig, ax)
    for k, c in (("face", "#60a5fa"), ("mouth", "#f87171"), ("eyes", "#fbbf24")):
        ax.plot(t, o["lpips_a"][k].numpy(), color=c, lw=1, label=f"{k}  {o['lpips_a'][k].mean():.3f}")
    ax.axvline(w / o["fps"], color="#e5e5ea", lw=0.8, ls=":")
    ax.set_xlabel("seconds of held-out video (dotted: the frame above)", color="#a0a0aa", fontsize=9)
    ax.set_ylabel("LPIPS ↓", color="#a0a0aa", fontsize=9)
    ax.legend(fontsize=9, frameon=False, labelcolor="#d0d0d8", ncols=3, loc="upper left")
    ax.set_xlim(0, t[-1])
    fig.tight_layout()
    p1.paste(plot_panel_wh(fig, size, size - tile - 50), (0, tile + 46))

    # 2. identity: similarity of every frame to one photo of the person
    p2 = dark(size)
    d = ImageDraw.Draw(p2)
    tile = (size - 4 * 8) // 3
    shown = (o["photo"], img(G[60]), img(A[60]))
    for j, (im, text) in enumerate(zip(shown, ("photo (training)", "real", "avatar"), strict=True)):
        p2.paste(cut(im, face_box(lg[60]) if j else box, tile), (8 + j * (tile + 8), 34))
        label(d, (8 + j * (tile + 8) + tile / 2, 18), text)
    fig, ax = plt.subplots(figsize=(5.12, 3.0))
    mpl_dark(fig, ax)
    bins = np.linspace(min(o["csim_g"].min(), o["csim_a"].min()).item(), 1, 40)
    for k, c, n in (("g", "#9ca3af", "real frames"), ("a", "#60a5fa", "avatar")):
        ax.hist(o[f"csim_{k}"].numpy(), bins=bins, color=c, alpha=0.75, label=f"{n}  {o[f'csim_{k}'].mean():.3f}")
    ax.set_xlabel("CSIM to the photo, per frame ↑", color="#a0a0aa", fontsize=9)
    ax.legend(fontsize=9, frameon=False, labelcolor="#d0d0d8", loc="upper left")
    fig.tight_layout()
    p2.paste(plot_panel_wh(fig, size, size - tile - 50), (0, tile + 46))

    # 3. expression, pose, gaze: the frame where the avatar's expression is furthest from the real one
    idx = o["control_idx"]
    k = int(o["aed"].argmax())
    fi = int(idx[k])
    p3 = dark(size)
    d = ImageDraw.Draw(p3)
    half = size // 2 - 18
    eb = face_box(lg[fi])
    for j, (im, text) in enumerate(zip((img(G[fi]), img(A[fi])), ("real", "avatar"), strict=True)):
        p3.paste(cut(im, eb, half), (12 + j * (half + 12), 34))
        label(d, (12 + j * (half + 12) + half / 2, 18), text)
    diff = (o["bs_a"][k] - o["bs_g"][k]).abs()
    diff[0] = 0
    y = half + 50
    for b in diff.argsort(descending=True)[:5].tolist():
        label(d, (14, y + 9), o["bs_names"][b], 16, (200, 200, 210), "lm")
        for j, (v, c) in enumerate(((o["bs_g"][k, b], GREY), (o["bs_a"][k, b], BLUE))):
            d.rectangle([200, y + j * 11, 200 + v.item() * (size - 215), y + j * 11 + 8], fill=c)
        y += 30
    label(d, (size / 2, size - 22), f"mean over {len(idx)} frames:  AED {o['aed'].mean():.3f}   "
          f"APD {o['apd'].mean():.1f}°   AGD {o['agd'].mean():.3f}", 17, (230, 230, 235))

    # 4. lip sync: the mouth a lip reader sees, real vs avatar, and LipScore
    p4 = dark(size)
    d = ImageDraw.Draw(p4)
    n, tile = 6, (size - 7 * 6) // 6
    for row, (R, text) in enumerate(((G, "real"), (A, "avatar"))):
        label(d, (10, 22 + row * (tile + 34)), text, 16, anchor="lm")
        for j in range(n):
            i = 100 + j * 6
            x0, y0, x1, y1 = lm.regions.mouth_box(lg[i, :, :2]).round().int().tolist()
            crop = to_img(img(R[i])[max(y0, 0):y1, max(x0, 0):x1]).resize((tile, tile), Image.LANCZOS)
            p4.paste(crop, (6 + j * (tile + 6), 36 + row * (tile + 34)))
    fig, ax = plt.subplots(figsize=(5.12, 2.2))
    mpl_dark(fig, ax)
    bars = {"real, 2 frames late": o["lipscore_real_shift2"], "real, 0.5 s late": o["lipscore_real_shift"],
            "avatar, 30k steps": o["lipscore_b"], "avatar, 60k steps": o["lipscore_a"]}
    ax.barh(list(bars)[::-1], list(bars.values())[::-1], color=["#60a5fa", "#93c5fd", "#9ca3af", "#9ca3af"])
    for i, v in enumerate(list(bars.values())[::-1]):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", color="#e5e5ea", fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("LipScore against the real video ↑", color="#a0a0aa", fontsize=9)
    ax.tick_params(colors="#d0d0d8")
    fig.tight_layout()
    top = 36 + 2 * (tile + 34)
    p4.paste(plot_panel_wh(fig, size, size - top), (0, top))

    save_sheet([p1, p2, p3, p4],
               [("appearance", "LPIPS per region, frame by frame"),
                ("identity", "ArcFace similarity to a photo"),
                ("expression, pose, gaze", "against the real frame it reproduces"),
                ("lip sync", "what a lip reader sees")],
               "avatar-1.jpg")

    # 5. temporal: one column of pixels through the face, over time (flicker shows as streaks)
    p5 = dark(size)
    d = ImageDraw.Draw(p5)
    xc = int(lg[:, 1, 0].nanmedian())
    y0, y1 = int(lg[:, :, 1].nanquantile(0.01)), int(lg[:, :, 1].nanquantile(0.99))
    for row, (R, text, fl) in enumerate(((G, "real", o["flicker_g"]), (A, "avatar", o["flicker_a"]))):
        slit = R[:, y0:y1, xc].permute(1, 0, 2)  # (H', T, 3)
        im = Image.fromarray(slit.numpy()).resize((size - 20, (size - 140) // 2), Image.LANCZOS)
        p5.paste(im, (10, 34 + row * ((size - 140) // 2 + 44)))
        label(d, (10, 20 + row * ((size - 140) // 2 + 44)), f"{text}   flicker {fl:.4f}", 16, anchor="lm")
    label(d, (size / 2, size - 46), f"tLP {o['tlp_a']:.4f} (60k)   {o['tlp_b']:.4f} (30k)", 18, (230, 230, 235))
    label(d, (size / 2, size - 20), "a column of pixels through the nose, over 14 s", 15, (150, 150, 160))

    # 6. motion: does the avatar blink and move when the person does?
    ear_g = lm.dynamics.eye_aspect_ratio(lg)
    ear_a = lm.dynamics.eye_aspect_ratio(la)
    bl_g, bl_a = lm.dynamics.blinks(ear_g, o["fps"]), lm.dynamics.blinks(ear_a, o["fps"])
    yaw_g = lm.dynamics.euler_angles(o["rot_g"])[:, 0].numpy()
    yaw_a = lm.dynamics.euler_angles(o["rot_a"])[:, 0].numpy()
    pd_g, pd_a = lm.dynamics.pose_diversity(o["rot_g"]), lm.dynamics.pose_diversity(o["rot_a"])
    fig, axs = plt.subplots(2, 1, figsize=(5.12, 5.12), sharex=True)
    mpl_dark(fig, axs)
    axs[0].plot(t, ear_g.numpy(), color="#9ca3af", lw=1.2, label=f"real: {bl_g.blinks} blinks")
    axs[0].plot(t, ear_a.numpy(), color="#60a5fa", lw=1, label=f"avatar: {bl_a.blinks} blinks")
    axs[0].set_title("eye openness (3D)", color="#c8c8d0", fontsize=10, loc="left")
    axs[1].plot(t, yaw_g, color="#9ca3af", lw=1.2, label=f"real: spread {pd_g['mean']:.1f}°")
    axs[1].plot(t, yaw_a, color="#60a5fa", lw=1, label=f"avatar: spread {pd_a['mean']:.1f}°")
    axs[1].set_title("head yaw (°)", color="#c8c8d0", fontsize=10, loc="left")
    axs[1].set_xlabel("seconds", color="#a0a0aa", fontsize=9)
    for ax in axs:
        ax.legend(fontsize=9, frameon=False, labelcolor="#d0d0d8", loc="lower left")
        ax.set_xlim(0, t[-1])
    fig.tight_layout()
    p6 = plot_panel(fig, size)

    # 7. 3D: per-landmark 3D error after aligning each avatar frame onto the real one
    ok = torch.isfinite(lg).all(-1).all(-1) & torch.isfinite(la).all(-1).all(-1)
    errs = []
    for i in torch.nonzero(ok)[:, 0].tolist():
        al = lm.geometry.umeyama(la[i], lg[i]).apply(la[i])
        eye = (lg[i, 33] - lg[i, 263]).norm()
        errs.append((al - lg[i]).norm(dim=-1) / eye * 100)
    errs = torch.stack(errs)
    per_point = errs.mean(0)
    shape = lg[ok].median(0).values
    p7 = dark(size)
    d = ImageDraw.Draw(p7)
    col = colormap((per_point / per_point.quantile(0.98)).clamp(0, 1).numpy())
    for j, deg in enumerate((0, 70)):
        a = np.deg2rad(deg)
        rot = torch.tensor([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], dtype=shape.dtype)
        v = (shape - shape.mean(0)) @ rot.T
        sc = (size * 0.42) / (v[:, :2].max(0).values - v[:, :2].min(0).values).max()
        pts = (v[:, :2] - v[:, :2].min(0).values) * sc + torch.tensor([12 + j * size / 2, 60.0])
        for i in v[:, 2].argsort(descending=True).tolist():
            x, y = pts[i].tolist()
            d.ellipse([x - 2.5, y - 2.5, x + 2.5, y + 2.5], fill=tuple(int(255 * q) for q in col[i]))
    label(d, (size / 4, 30), "front", 16)
    label(d, (3 * size / 4, 30), "side", 16)
    worst_region = {r: per_point[idx_].mean().item() for r, idx_ in
                    {"lips": [61, 291, 0, 17, 13, 14, 78, 308], "eyes": [33, 133, 362, 263, 159, 386],
                     "nose": [1, 2, 98, 327], "jaw": [152, 172, 397, 136, 365]}.items()}
    y = size - 120
    for r, v in sorted(worst_region.items(), key=lambda x: -x[1]):
        label(d, (size / 2, y), f"{r}: {v:.1f}% of eye distance", 17, (220, 220, 228))
        y += 24
    label(d, (size / 2, size - 18), "colour: mean 3D landmark error over the held-out frames", 15, (150, 150, 160))

    # 8. realism: the avatar's frames as a set, against real frames of the person
    fig, axs = plt.subplots(1, 3, figsize=(5.12, 5.12))
    mpl_dark(fig, axs)
    for ax, (key, name) in zip(axs, (("fid", "FID ↓"), ("kid", "KID ↓"), ("cmmd", "CMMD ↓")), strict=True):
        vals = [o[f"{key}_g"], o[f"{key}_b"], o[f"{key}_a"]]
        ax.bar(["real", "30k", "60k"], vals, color=["#9ca3af", "#93c5fd", "#60a5fa"])
        ax.set_title(name, color="#c8c8d0", fontsize=11)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3g}", ha="center", va="bottom", color="#e5e5ea", fontsize=9)
        ax.tick_params(axis="x", colors="#d0d0d8", labelsize=9)
    fig.text(0.5, 0.06, f"CPBD sharpness ↑   real {o['cpbd_g'].mean():.2f}   30k {o['cpbd_b'].mean():.2f}   "
             f"60k {o['cpbd_a'].mean():.2f}", ha="center", color="#e5e5ea", fontsize=10)
    fig.text(0.5, 0.015, "each set against 370 training frames of the person", ha="center", color="#8a8a94",
             fontsize=8.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    p8 = plot_panel(fig, size)

    save_sheet([p5, p6, p7, p8],
               [("temporal stability", "flicker, tLP"),
                ("motion", "blinks and head movement"),
                ("3D", "3D landmark error, aligned"),
                ("realism", "FID, KID, CMMD as sets; CPBD")],
               "avatar-2.jpg")




if __name__ == "__main__":
    images = Path(sys.argv[1])
    if sys.argv[-1] == "avatar":  # images = likeness-capture's out/final: insta/ and runs/insta-{60k,30k}/
        avatar_figures(images / "insta", images / "runs" / "insta-60k", images / "runs" / "insta-30k",
                       Path(tempfile.gettempdir()) / "likeness-metrics-readme-avatar.pt")
        sys.exit()
    what = sys.argv[-1] if sys.argv[-1] in ("figure", "tables") else "both"
    other = Path(sys.argv[2]) if what != "tables" else None
    if what in ("figure", "both"):
        figure(images, other)
    if what in ("tables", "both"):
        example_tables(images)
