# Protocols

A protocol fixes everything that decides a number: which samples, which metrics, every parameter. It has a
name and a version (`insta-heldout-v1`), and a hash of its parameters and metric set. Changing any parameter
changes the hash, and reports with different hashes refuse to be tabulated or compared together, so two numbers
in one table were measured with the same settings. Input files (frames, landmark files) are not hashed: compare
methods on the same inputs.

```bash
likeness-metrics protocols                       # every protocol, its inputs and its parameters
likeness-metrics eval <protocol> --method NAME --out report.json [inputs] [--set key=value ...] [--device cuda]
likeness-metrics table a.json b.json [--latex]   # methods as rows, best value in bold
likeness-metrics compare a.json b.json           # paired difference, confidence interval, p-value
```

## Which protocol

| Task | Protocol | Reports |
|---|---|---|
| Self-reenactment / novel views on held-out frames | `paired-images-v1` | PSNR, SSIM, LPIPS (full frame and per region); AKD, AED, APD, AGD with `control=true` |
| The INSTA benchmark (monocular head avatars) | `insta-heldout-v1` | the same, on INSTA's last 350 frames per subject |
| Cross-reenactment / animation | `cross-reenact-v1` | CSIM, AED, APD, AGD per frame; face rate, FID, KID, CMMD per run |
| Audio-driven talking video | `talking-video-v1` | LSE-D, LSE-C, AV offset, flicker; LMD, tLP, FVD with ground truth |
| Audio-driven 3D faces | `speech-3d-v1` | LVE, FDD; frame-weighted LVE per run |
| 3D reconstruction against scans | `scan-to-mesh-v1` | scan-to-mesh median, mean, std per scan and pooled (NoW-style) |

## Inputs

Outputs are matched to ground truth **by file name**; a missing output is an error, never silently skipped.

**`paired-images-v1`**: `--renders DIR --gt DIR [--landmarks FILE]`, the same image names in both folders.
Images with alpha are composited over `background`. `--landmarks` adds per-region scores; it is JSON of the
ground-truth frames' landmarks in pixels:

```json
{"scheme": "mediapipe", "frames": {"00001.png": [[x, y], ...], "00002.png": [[x, y], ...]}}
```

**`insta-heldout-v1`**: `--data <subject>/ --renders DIR [--landmarks FILE]`, where `<subject>/images/*.png` is
an INSTA subject as distributed. The last `test_frames` (350) frames are held out, composited on black, scored
with LPIPS (vgg). Renders are named like the source frames.

**`cross-reenact-v1`**: `--renders DIR --driver DIR --source IMAGE [--real DIR]`. Renders are named like the
driving frames they were driven by. For several pairs in one report, pass a folder as `--source`:

```
source/<pair>.png      renders/<pair>/*.png      driver/<pair>/*.png
```

**`talking-video-v1`**: `--renders DIR --audio DIR [--gt DIR]`, one folder of 25 fps frames per clip:

```
renders/<clip>/*.png      audio/<clip>.wav (16 kHz)      gt/<clip>/*.png (optional)
```

Set `crop=none` when the renders are already 224 × 224 face crops.

**`speech-3d-v1`**: `--pred DIR --gt DIR --lip-vertices FILE --upper-vertices FILE [--templates PATH]`, with
`<seq>.npy` vertex sequences `(T, V, 3)` and index files as `.npy` or text. Templates default to each
ground-truth sequence's first frame.

**`scan-to-mesh-v1`**: `--pred DIR --gt DIR`:

```
gt/<id>.obj      gt/<id>.pp (MeshLab picked points, or .npy / .txt)
pred/<id>.obj    pred/<id>_landmarks.npy (the same landmarks on the reconstruction, same order)
```

`--set unit_scale=1000` turns metres into millimetres.

## Parameters

Every protocol's defaults are printed by `likeness-metrics protocols`. Override with
`--set key=value` (values are JSON: `--set 'lpips_net="vgg"' control=true region_erode_px=2`). Any change
shows in the report's hash; a report never mixes settings silently.

## Reports

`eval` writes one JSON per method:

| Field | Contents |
|---|---|
| `schema` | the report format's version (currently 1); `load` refuses other versions |
| `protocol`, `protocol_hash`, `params` | what was measured, exactly |
| `method` | the name tables use |
| `sample_ids`, `samples` | every sample's score per metric; `null` where a metric doesn't apply (mouth interior with the mouth closed, no face found) |
| `summary` | per metric: n, mean, std, median, min, max, 95% bootstrap interval |
| `aggregate` | set-level metrics (FID, KID, CMMD, pooled scan statistics, face rate) |
| `directions` | whether higher or lower is better, per metric |
| `provenance` | library, torch and Python versions, platform, device, time, the sha256 of every judge network used, and notes (e.g. a set-level metric left out) |

The file is standard JSON: a non-finite number would be written as `null`. PSNR is capped at
`psnr_max_db` (100 dB) in the image protocols, so an exact copy scores 100 rather than infinity.

Because samples are kept, any report can be re-summarised or compared with another later without
re-running the method. `compare` pairs the two reports' shared samples, so it is only valid within one
protocol and hash, which it checks.

```
$ likeness-metrics compare blur.json jpeg.json --metrics lpips lpips/eyes
lpips: blur - jpeg = -0.054  95% CI [-0.05571, -0.05243]  p = 0.0001  n = 35  (blur better)
lpips/eyes: blur - jpeg = -0.05933  95% CI [-0.07001, -0.04915]  p = 0.0001  n = 35  (blur better)
```

(Two degraded copies of 35 held-out INSTA frames, blurred and JPEG-compressed; `scripts/readme_assets.py` regenerates it.)

## Your own protocol

A protocol is a small class: its metrics with their direction, default parameters, and a `score` for one sample.

```python
import likeness_metrics as lm


class MyHeldOut(lm.Protocol):
    name, version = "my-heldout", 1
    metrics = {"psnr": "higher", "lpips": "lower"}
    defaults = {"lpips_net": "vgg"}

    def score(self, sample):
        return {"psnr": lm.appearance.psnr(sample["render"], sample["image"]).item(),
                "lpips": lm.appearance.lpips(sample["render"], sample["image"], net=self.params["lpips_net"]).item()}


report = MyHeldOut().evaluate(((name, {"render": r, "image": g}) for name, r, g in my_frames), method="mine")
report.save("mine.json")
```

Return `None` for a metric that doesn't apply to a sample. For set-level metrics, define `set_metrics` and
`score_set()`; `begin()` runs before the first sample. Bump `version` whenever the definition changes.
