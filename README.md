<h1 align="center">likeness-metrics</h1>

<p align="center">
  <strong>Measure how good a digital human is: does it look like the person, follow the motion, speak in
  sync, hold up in 3D, and run fast enough?</strong>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3b82f6">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA%20%7C%20MPS-3b82f6">
</p>

<p align="center">
  <img src="docs/images/what-it-measures.jpg" width="100%" alt="One INSTA frame scored four ways: region masks from landmarks, an LPIPS error map, MediaPipe pose and gaze, and ArcFace identity similarity" />
</p>
<p align="center"><sub>INSTA <code>person_0004</code>: region masks from landmarks, an LPIPS error map between two frames, MediaPipe head pose and gaze, ArcFace identity.</sub></p>

Judging a digital human (a head avatar, a talking head, a reconstructed face) takes a dozen metrics from a
dozen codebases, each with its own crops, masks, resizes and backbones. Scores from different tools, or from
two versions of your own pipeline, quietly stop being comparable. likeness-metrics is the whole evaluation in
one PyTorch library, with every one of those choices fixed, stated and checked against the original
implementation.

- **Everything in one place.** Appearance, identity, expression, pose, gaze, lip sync, temporal stability,
  3D, realism, tracking and speed, behind one API and one report format.
- **Numbers that match the originals.** LPIPS, ArcFace, FID, CLIP, SyncNet and the formulas behind FID, KID,
  CMMD, LSE and LVE are tested against their reference implementations, from bit-exact to within 1e-5
  ([parity](docs/PARITY.md)).
- **Real gains, not noise.** Per-frame scores, a confidence interval on every average, and a paired test when
  you compare two models or two versions of one.
- **Where it fails, not just how much.** Scores for the face, mouth, mouth interior and eyes, frame by frame.
- **Your data, as it is.** Point it at folders of renders and get a JSON report and a table, on CPU, CUDA or
  Apple silicon. Model weights download from their original sources; nothing is bundled.

## Metrics

| Question | Metrics |
|---|---|
| [Does it reproduce the real frame?](docs/METRICS.md#appearance) | PSNR, SSIM, LPIPS, L1, MSE, all per region (face, mouth, mouth interior, eyes); oral LPIPS |
| [Is it still the same person?](docs/METRICS.md#identity) | CSIM (several face alignments), 3DMM identity similarity, identity drift over time, identity across views |
| [Does it follow the driver?](docs/METRICS.md#control) | AED, APD, AGD (gaze proxy), AKD, landmark adherence |
| [Does the mouth match the speech?](docs/METRICS.md#speech) | LSE-D, LSE-C, AV offset, LMD, LipScore, AVS_u, AVS_m, AVS_v, LVE, FDD |
| [Does it hold up in motion?](docs/METRICS.md#temporal) | jitter, flicker, tLP, FVD |
| [Does it move like a person?](docs/METRICS.md#motion-dynamics) | head, lip, eyebrow and hand speed and acceleration |
| [Is the 3D right?](docs/METRICS.md#geometry) | scan-to-mesh, per-region scan error, chamfer, F-score, normal consistency, depth and normal errors, multi-view consistency |
| [Does it look real?](docs/METRICS.md#realism) | FID, KID, CMMD |
| [Is the capture right?](docs/METRICS.md#tracking) | NME (any normaliser, per region), AUC, failure rate, reprojection error |
| [Can it be used?](docs/METRICS.md#efficiency) | latency, FPS, peak memory, parameters, size on disk |

What each one measures, what it needs and its pitfalls: [METRICS.md](docs/METRICS.md).

## Which metrics for which task

| Task | Protocol | Report | Needs |
|---|---|---|---|
| Head avatar from video, self-reenactment | `paired-images-v1`, `insta-heldout-v1` | PSNR, SSIM, LPIPS per region; AKD, AED, APD | held-out real frames |
| Multi-view avatar, novel views | `paired-images-v1` on held-out cameras | the same, plus multi-view consistency | held-out cameras |
| Cross-reenactment, one-shot animation | `cross-reenact-v1` | CSIM, AED, APD, AGD, FID, KID, CMMD | a source photo, driving video, real images |
| Audio-driven talking video | `talking-video-v1` | LSE-D, LSE-C, AV offset, flicker; LMD, tLP, FVD | audio; ground-truth video for the last three |
| Audio-driven 3D faces | `speech-3d-v1` | LVE, FDD | ground-truth vertex sequences |
| 3D face reconstruction | `scan-to-mesh-v1` | scan-to-mesh median, mean, std (NoW-style) | scans with landmarks |
| Face tracking and capture | functions | NME per region, AUC, reprojection error, jitter | annotated landmarks, or none |
| Real-time avatars | functions | latency, FPS, peak memory, model size | none |

Protocols, data layouts and reports: [PROTOCOLS.md](docs/PROTOCOLS.md).

## Install

```bash
pip install "likeness-metrics[mediapipe,flow,arcface] @ git+https://github.com/raincrash/likeness-metrics"
likeness-metrics weights fetch vgg16 lpips-vgg arcface-buffalo-l mediapipe-face-landmarker
```

The core needs only PyTorch and numpy; the extras add the MediaPipe judge, optical flow and the one-time
ArcFace conversion. Each metric's weights and licences: [WEIGHTS.md](docs/WEIGHTS.md).

## Quick start

```python
import likeness_metrics as lm

lm.appearance.lpips(render, photo, mask=face, net="vgg")              # perceptual error inside the face
lm.identity.csim(lm.identity.embed(render), lm.identity.embed(photo))  # still the same person?
lm.speech.sync(face_frames, *lm.speech.read_wav("clip.wav"))           # LSE-D, LSE-C, AV offset

lm.summarize(per_frame_lpips)                # mean with a 95% bootstrap interval
lm.paired_bootstrap(mine, baseline)          # is the improvement real?
```

Or score a whole benchmark from folders of renders:

```bash
likeness-metrics eval paired-images-v1 --renders out/ --gt test/ --landmarks test.json --method mine --out mine.json
likeness-metrics table mine.json baseline.json
likeness-metrics compare mine.json baseline.json
```

## Documentation

- [METRICS.md](docs/METRICS.md): every metric explained, grouped by question
- [PROTOCOLS.md](docs/PROTOCOLS.md): running benchmarks, data layouts, reports, writing your own protocol
- [PARITY.md](docs/PARITY.md): agreement with each reference implementation, and what isn't verified yet
- [WEIGHTS.md](docs/WEIGHTS.md): the pretrained judges, their sources and licences

## Licence

MIT. The judge networks keep their own licences: ArcFace's weights are for non-commercial research, SyncNet's
terms are unstated ([WEIGHTS.md](docs/WEIGHTS.md)).
