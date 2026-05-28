"""Regenerate the README figure and example table from an INSTA subject (frames with alpha).

    uv run python scripts/readme_assets.py <INSTA>/person_0004/images <another person's frame> [figure]
    uv run python scripts/readme_assets.py <INSTA>/person_0004/images tables

Writes docs/images/what-it-measures.jpg and prints the example tables. Needs the vgg16, lpips-vgg, arcface,
mediapipe weights fetched.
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


if __name__ == "__main__":
    images = Path(sys.argv[1])
    what = sys.argv[-1] if sys.argv[-1] in ("figure", "tables") else "both"
    other = Path(sys.argv[2]) if what != "tables" else None
    if what in ("figure", "both"):
        figure(images, other)
    if what in ("tables", "both"):
        example_tables(images)
