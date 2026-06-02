"""End-to-end smoke test of the installed package, as a user would run it: makes two "methods" of renders
against synthetic ground truth, scores both with ``likeness-metrics eval paired-images-v1``, then checks the
reports and that ``table`` and ``compare`` run. Needs the ``alexnet`` and ``lpips-alex`` weights.

    python scripts/ci_smoke.py WORKDIR
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def run(*args: str) -> str:
    out = subprocess.run(["likeness-metrics", *args], check=True, capture_output=True, text=True)
    print(out.stdout)
    return out.stdout


def main(work: str) -> None:
    work = Path(work)
    rng = np.random.default_rng(0)
    gt = work / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    frames = {}
    for i in range(6):
        x = np.linspace(0, 1, 96)
        img = np.stack([np.outer(x, x), np.outer(x[::-1], x), np.full((96, 96), i / 6)], -1)
        img = np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1)
        frames[f"{i:05d}.png"] = img
        Image.fromarray((img * 255).round().astype(np.uint8)).save(gt / f"{i:05d}.png")
    for method, noise in (("good", 0.02), ("bad", 0.15)):
        d = work / method
        d.mkdir(exist_ok=True)
        for name, img in frames.items():
            noisy = np.clip(img + rng.normal(0, noise, img.shape), 0, 1)
            Image.fromarray((noisy * 255).round().astype(np.uint8)).save(d / name)
        run("eval", "paired-images-v1", "--renders", str(d), "--gt", str(gt), "--method", method,
            "--out", str(work / f"{method}.json"), "--device", "cpu")

    reports = {m: json.loads((work / f"{m}.json").read_text()) for m in ("good", "bad")}
    for m, r in reports.items():
        assert r["method"] == m, r.keys()
    table = run("table", str(work / "good.json"), str(work / "bad.json"))
    assert "good" in table and "bad" in table
    run("compare", str(work / "good.json"), str(work / "bad.json"))

    text = json.dumps(reports["good"])
    assert "lpips" in text and "psnr" in text, "missing metrics in the report"
    print("smoke test passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
