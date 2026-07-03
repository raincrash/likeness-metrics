<h1 align="center">likeness-metrics</h1>

<p align="center">
  <strong>Measure how good a digital human is: does it look like the person, follow the motion, speak in
  sync, move naturally, hold up in 3D, and run fast enough?</strong>
</p>

<p align="center">
  <a href="https://github.com/raincrash/likeness-metrics/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/raincrash/likeness-metrics/actions/workflows/test.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-3b82f6"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3b82f6">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA%20%7C%20MPS-3b82f6">
</p>

<p align="center">
  <img src="docs/images/what-it-measures.jpg" width="100%" alt="One INSTA frame scored four ways: region masks from landmarks, an LPIPS error map, MediaPipe pose and gaze, and ArcFace identity similarity" />
</p>
<p align="center"><sub>INSTA <code>person_0004</code>: region masks from landmarks, an LPIPS error map between two frames, MediaPipe head pose and gaze, ArcFace identity.</sub></p>

Judging a digital human (a head avatar, a talking head, a reconstructed face) takes dozens of metrics from
dozens of codebases, each with its own crops, masks, resizes and backbones. Scores from different tools, or
from two versions of your own pipeline, quietly stop being comparable. likeness-metrics is the whole evaluation
in one PyTorch library, with every one of those choices fixed, stated and checked against the original
implementation.

- **Everything in one place.** Appearance, identity, expression, pose, gaze, lip sync, motion, temporal
  stability, 3D, realism, tracking and speed, behind one API and one report format.
- **Numbers that match the originals.** Each learned metric runs the original network with the original
  weights and preprocessing, and is tested against its reference code, from bit-exact to within 1e-4
  ([PARITY.md](docs/PARITY.md)). Where a paper published no code, the definition is written down and tested.
- **Real gains, not noise.** Per-frame scores, a confidence interval on every average, and a paired test when
  you compare two models or two versions of one.
- **Where it fails, not just how much.** Scores for the face, mouth, oral cavity and eyes, frame by frame.
- **Your data, as it is.** Point it at folders of renders and get a JSON report and a table, on CPU, CUDA or
  Apple silicon. Model weights download from their original sources, under their own licences; none are bundled.

**Contents:** [Install](#install) · [Quick start](#quick-start) · [Which metrics, when](#which-metrics-when) ·
[Which metrics for which task](#which-metrics-for-which-task) · [One avatar, evaluated](#how-it-works-one-avatar-evaluated) ·
[Command line](#command-line) · [Inputs and conventions](#inputs-and-conventions) ·
[Weights and licences](#weights-and-licences) · [Documentation](#documentation)

## Install

From this repository (it is not on PyPI):

```bash
pip install "likeness-metrics[mediapipe] @ git+https://github.com/raincrash/likeness-metrics"
```

The core needs only PyTorch, numpy and Pillow. Extras add what some metrics need:

| Extra | Adds | Needed for |
|---|---|---|
| `mediapipe` | MediaPipe Tasks | anything that finds faces or hands itself: control, crops, regions from images, dynamics, LipScore, AVS |
| `arcface` | onnx | the one-time conversion of ArcFace's ONNX file (CSIM) |
| `flow` | torchvision | RAFT optical flow (flicker) |
| `sharpness` | scikit-image | CPBD |

Then fetch the weights for the metrics you use (PSNR, SSIM, L1, landmarks, geometry and statistics need none).
Each fetch shows the licence and asks first — several judges are **research-only**
([Weights and licences](#weights-and-licences)):

```bash
likeness-metrics weights list
likeness-metrics weights fetch vgg16 lpips-vgg dists mediapipe-face-landmarker
```

## Quick start

```python
import likeness_metrics as lm

lm.appearance.lpips(render, photo, mask=face)                          # perceptual error inside the face
lm.identity.csim(lm.identity.embed(render), lm.identity.embed(photo))  # still the same person?
lm.speech.sync(lm.speech.crop_faces(frames), *lm.speech.read_wav("clip.wav"))  # lip sync
lm.paired_bootstrap(mine, baseline)                                    # is the improvement real?
```

Images are `(N, H, W, 3)` tensors in [0, 1]. Every metric states its direction (↑ higher is better, ↓ lower
is better) in the tables below and records it in reports, so tables bold the right method automatically.

## Which metrics, when

Every metric answers one question by comparing the avatar's output with something — and what you *have* to
compare against decides what you can report. Start from the question, check what it needs:

| Question | Needs | Metrics |
|---|---|---|
| [Does it reproduce the real frame?](docs/METRICS.md#appearance) | paired real frames | PSNR, SSIM (and its map), MS-SSIM, LPIPS (alex, vgg), DISTS, L1, MSE, each per region (face, mouth, mouth interior, eyes); oral LPIPS |
| [Is it still the same person?](docs/METRICS.md#identity) | any photo of the person | CSIM (four face alignments), 3DMM identity similarity, identity drift over time, identity across views |
| [Does it follow the driver?](docs/METRICS.md#control) | the driving frames | AED (expression), APD (pose), AGD (gaze), AKD (keypoints), landmark adherence |
| [Does the mouth match the speech?](docs/METRICS.md#speech) | the audio (± real video) | LSE-D, LSE-C, AV offset, LMD, LipScore, AVS_u, AVS_m, AVS_v; for 3D faces LVE, FDD |
| [Does it hold up in motion?](docs/METRICS.md#temporal) | the sequence itself (± real video) | jitter, flicker, tLP, FVD |
| [Does it move like a person?](docs/METRICS.md#motion-dynamics) | real footage to compare with | head, lip, eyebrow and hand speed and acceleration; blink rate and duration; head-pose diversity |
| [Is the 3D right?](docs/METRICS.md#geometry) | a scan, mesh or depth | scan-to-mesh (NoW-style), per-region scan error, point-to-surface, vertex-to-vertex, chamfer, F-score, normal consistency, depth AbsRel / RMSE / δ, normal angular error, multi-view consistency |
| [Does it look real?](docs/METRICS.md#realism) | an unpaired set of real images | FID, KID, CMMD, E-FID (expressions), CPBD (sharpness; needs nothing) |
| [Is the capture right?](docs/METRICS.md#tracking) | annotated landmarks | NME (interocular or box, per region), AUC, failure rate, reprojection error, pose and expression jitter |
| [Can it be used?](docs/METRICS.md#efficiency) | nothing | latency (mean, p50, p95), FPS, peak memory, parameters, size on disk |
| [How sure is the number?](docs/METRICS.md#statistics) | per-sample scores | bootstrap confidence interval on every mean, paired bootstrap test between two methods |

Rules of thumb, learned the hard way:

- **Have paired ground truth?** Lead with LPIPS and the per-region scores (the mouth interior and eyes are
  where avatars fail); PSNR and SSIM alone reward blur. Add DISTS when outputs are sharp but not pixel-aligned.
- **No ground truth** (cross-reenactment, generation)? Pixel metrics are meaningless: use identity (CSIM),
  control (AED, APD, AGD, AKD) against the driver, and set-level realism (FID, KID, CMMD, E-FID) against real
  footage. Prefer KID at the few hundred images of a typical test set; FID is biased there.
- **Audio-driven?** Frame metrics miss lip sync entirely — a clip half a second late scores the same. Add
  LSE-D/LSE-C, LipScore or AVS, plus blinks and head-pose diversity to catch frozen or timer-driven motion.
- **Per-frame perfection isn't enough.** A method can win every frame metric and still flicker or jitter;
  report at least one temporal metric on any video.
- **Always say which variant.** LPIPS alex vs vgg, the CSIM face alignment, the FID resize: each moves numbers
  more than many method differences. Reports record them; keep them fixed across methods.
- **Never compare means alone.** Test sets are small; use the paired test (`compare`) before claiming a win.

The full catalogue — every function, what it compares against and its direction — is folded below; exact
definitions and pitfalls are in [METRICS.md](docs/METRICS.md).

<details>
<summary><b>Every metric: what it compares against and the function that computes it</b></summary>

† scored by a pretrained judge network (weights fetched separately). ↑ higher is better, ↓ lower is better,
≈ closest to real data is best.

| Metric | Compares against | | Function |
|---|---|---|---|
| PSNR, SSIM, MS-SSIM | paired real frame | ↑ | `appearance.psnr`, `appearance.ssim` (map: `appearance.ssim_map`), `appearance.ms_ssim` |
| LPIPS†, DISTS† | paired real frame | ↓ | `appearance.lpips`, `appearance.dists` |
| L1, MSE | paired real frame | ↓ | `appearance.l1`, `appearance.mse` |
| any of these per region | paired real frame + landmarks | | `appearance.by_region(metric, pred, gt, regions.from_landmarks(lms, H, W))` |
| oral LPIPS† | paired real frame + landmarks | ↓ | `appearance.oral_lpips` |
| CSIM† | a photo of the person | ↑ | `identity.csim(identity.embed(a), identity.embed(b))`; `alignment=` picks the crop |
| 3DMM identity† | a photo of the person | ↑ | `identity.csim(identity.embed_3dmm(a), identity.embed_3dmm(b))` |
| identity drift, cross-view† | the sequence itself | ↑ | `identity.drift`, `identity.cross_view` |
| AED, APD, AGD, AKD† | the driving frames | ↓ | `control.compare_faces(*control.read([output, driver]))` |
| landmark adherence | the driving frames | ↓ | `control.landmark_adherence` |
| LSE-D, LSE-C, AV offset† | the audio | ↓ ↑ ↓ | `speech.sync(speech.crop_faces(frames), audio, rate)` |
| LMD | paired real video | ↓ | `speech.landmark_distance` |
| LipScore† | paired real video | ↑ | `speech.lipscore` |
| AVS_u† | the audio | ↑ | `speech.avhubert_sync(frames, audio)` |
| AVS_m, AVS_v† | the audio + paired real video | ↑ | `speech.avhubert_sync(frames, audio, gt=real)` |
| LVE, FDD | real 3D vertex sequences | ↓ | `speech.lip_vertex_error`, `speech.fdd` |
| jitter | the sequence itself | ↓ | `temporal.jitter` |
| flicker† | the sequence itself (real video optional) | ↓ | `temporal.flicker` |
| tLP† | paired real video | ↓ | `temporal.tlp` |
| FVD† | a set of real videos | ↓ | `temporal.fvd(temporal.fvd_features(a), temporal.fvd_features(b))` |
| head, lip, brow, hand motion | real footage of people | ≈ | `dynamics.summary` |
| blinks | real footage of people | ≈ | `dynamics.blinks` |
| head-pose diversity | real footage of people | ≈ | `dynamics.pose_diversity` |
| scan-to-mesh, region errors | 3D scans | ↓ | `geometry.scan_to_mesh`, `geometry.scan_region_errors` |
| point-to-surface | a mesh | ↓ | `geometry.point_to_surface` |
| vertex-to-vertex | meshes in the same topology | ↓ | `geometry.vertex_to_vertex` |
| chamfer, F-score, normal consistency | real geometry | ↓ ↑ ↑ | `geometry.chamfer`, `geometry.fscore`, `geometry.normal_consistency` |
| depth and normal errors | real depth / normals | ↓ | `geometry.depth_errors`, `geometry.normal_errors` |
| multi-view consistency | the other views | ↓ | `geometry.multiview_consistency` |
| FID, KID† | a set of real images | ↓ | `realism.frechet_distance`, `realism.kernel_inception_distance` on `realism.features` |
| CMMD† | a set of real images | ↓ | `realism.cmmd` on `realism.features(..., "clip")` |
| E-FID† | a set of real images | ↓ | `realism.frechet_distance` on `realism.expression_features` |
| CPBD | nothing (no reference) | ↑ | `realism.cpbd` |
| NME, AUC, failure rate | annotated landmarks | ↓ ↑ ↓ | `tracking.nme`, `tracking.auc`, `tracking.failure_rate`, `tracking.nme_by_region` |
| reprojection error | 2D landmarks + cameras | ↓ | `tracking.reprojection_error` |
| pose and expression jitter | the sequence itself | ↓ | `temporal.jitter(params[:, None])` |
| latency, FPS, memory, size | nothing | ↓ | `efficiency.time_fn`, `efficiency.peak_memory`, `efficiency.parameter_count`, `efficiency.size_on_disk` |
| confidence interval, paired test | per-sample scores | | `summarize`, `paired_bootstrap` |

</details>

## Which metrics for which task

Each protocol fixes the metric set, every parameter and the data layout for one task, so numbers are
comparable across methods and papers; details in [PROTOCOLS.md](docs/PROTOCOLS.md).

| Task | Protocol (one command) | It reports | Worth adding (functions) |
|---|---|---|---|
| Head avatar from video, self-reenactment | `paired-images-v1`, `insta-heldout-v1` | PSNR, SSIM, LPIPS, per region | MS-SSIM, DISTS, oral LPIPS, AKD, AED, APD, CPBD |
| Multi-view avatar, novel views | `paired-images-v1` on held-out cameras | the same | multi-view consistency, cross-view identity |
| Cross-reenactment, one-shot animation | `cross-reenact-v1` | CSIM, AED, APD, AGD; FID, KID, CMMD with real images | landmark adherence, 3DMM identity, E-FID |
| Audio-driven talking video | `talking-video-v1` | LSE-D, LSE-C, AV offset, flicker; with real video LMD, tLP, FVD | AVS_u, AVS_m, AVS_v, LipScore, E-FID, CPBD, blinks, pose diversity, identity drift |
| Audio-driven 3D faces | `speech-3d-v1` | LVE, FDD | |
| 3D face reconstruction | `scan-to-mesh-v1` | scan-to-mesh median, mean, std (NoW-style) | per-region scan error, chamfer, F-score |
| Face tracking and capture | | | NME per region, AUC, failure rate, reprojection error, jitter |
| Real-time avatars | | | latency, FPS, peak memory, model size |

## How it works: one avatar, evaluated

A real avatar through the library: a 3D Gaussian head avatar
([likeness-splat](https://github.com/raincrash/likeness-splat)) trained on the first 1,110 frames of INSTA
`person_0004`, rendered at the 350 frames it never saw, after 30k and 60k training steps. Every number comes
from this library.

<p align="center">
  <img src="docs/images/avatar-1.jpg" width="100%" alt="The avatar against the held-out real frames: LPIPS per region over time with the worst mouth frame, ArcFace similarity to a photo for real and avatar frames, the frame where the avatar's expression differs most, and LipScore against the real video" />
</p>
<p align="center"><sub><b>Does it look and act like the person?</b> Pose follows the real frames within 1.6° and
identity almost matches the real frames' own score (0.78 against 0.80). The mouth is the weakest region (LPIPS
0.19 against 0.14 for the whole face), and a lip reader finds its mouth further from the real speech than the
real video played half a second late.</sub></p>

<p align="center">
  <img src="docs/images/avatar-2.jpg" width="100%" alt="Temporal slit-scans of real and avatar video with flicker and tLP, eye openness and head yaw over time for real and avatar, 3D landmark error per point, and FID, KID, CMMD and CPBD for real and avatar frames" />
</p>
<p align="center"><sub><b>Does it hold up over time, in 3D, and as a whole?</b> Head motion and flicker match
the real video, but the avatar never blinks where the person blinks three times. Its frames are blurrier (CPBD
0.26 against 0.41) and, as a set, twice as far from real footage (FID 35 against 18).</sub></p>

## Command line

Score a whole benchmark from folders, then compare methods:

```bash
likeness-metrics protocols                       # every protocol, its inputs and parameters
likeness-metrics eval paired-images-v1 --renders out/ --gt test/ --landmarks test.json --method mine --out mine.json
likeness-metrics eval talking-video-v1 --renders clips/ --audio wav/ --gt real_clips/ --method mine --out talk.json
likeness-metrics table mine.json baseline.json   # one row per method; --latex for papers
likeness-metrics compare mine.json baseline.json # paired bootstrap per metric
```

A report is JSON: per-sample scores, summaries with confidence intervals, the protocol and its version, its
parameters (change them with `--set key=value`), and the weights that scored each metric.

## Inputs and conventions

- **Tensors.** Inputs are torch tensors (numpy arrays are converted). Images are channels-last
  `(..., H, W, 3)` in [0, 1], masks `(..., H, W)` bool, landmarks `(..., K, 2|3)` in pixels, point sets
  `(N, 3)`. Leading dimensions are samples; a metric returns one value per sample.
- **Devices and precision.** Arithmetic runs on the input's device: float64 on CPU, float32 on MPS. Parity
  tests run in float64 with tight tolerances and on MPS with float32 ones.
- **Landmarks.** MediaPipe's 478 points or the 68-point scheme (`scheme="68"`). Where a reference used another
  detector, MediaPipe stands in and the difference is measured in [PARITY.md](docs/PARITY.md); pass your own
  landmarks to match a paper exactly.
- **Video and audio.** 25 fps for SyncNet, LipScore and AV-HuBERT, as those networks were trained; audio
  16 kHz mono.

## Weights and licences

The code is MIT. The judge networks keep their own licences, and several are for **research only**: ArcFace
(CSIM), Deep3DFaceRecon (3DMM identity, E-FID), Auto-AVSR (LipScore) and AV-HuBERT (AVS). SyncNet's terms are
unstated. `likeness-metrics weights list` shows each one's terms, and every report records the weights it
used. Sources, checksums, offline use: [WEIGHTS.md](docs/WEIGHTS.md).

## Documentation

- [METRICS.md](docs/METRICS.md): every metric explained, grouped by question
- [PROTOCOLS.md](docs/PROTOCOLS.md): running benchmarks, data layouts, reports, writing your own protocol
- [PARITY.md](docs/PARITY.md): agreement with each reference implementation, and what isn't verified yet
- [WEIGHTS.md](docs/WEIGHTS.md): the pretrained judges, their sources, checksums and licences

## Licence

MIT for the code. Judge weights keep their own licences ([WEIGHTS.md](docs/WEIGHTS.md)).
