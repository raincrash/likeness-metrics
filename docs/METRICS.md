# Metrics

Every metric, grouped by the question it answers about an avatar. For each: what it measures, what it needs to
compare against, which direction is better, how to call it, and what to watch out for. Agreement with
reference implementations is in [PARITY.md](PARITY.md); running whole benchmarks is in
[PROTOCOLS.md](PROTOCOLS.md).

**Conventions.** Inputs are torch tensors (numpy, MLX and JAX arrays are converted). Images are channels-last
`(..., H, W, 3)` in [0, 1], masks `(..., H, W)` bool, landmarks `(..., K, 2|3)`, point sets `(N, 3)`. Leading
dimensions are samples: a metric returns one value per sample, on the input's device. Arithmetic is float64,
float32 on MPS; the SyncNet, RAFT and I3D judges always run in float32. Metrics marked † are scored by a pretrained *judge* network: they inherit its biases, its
weights are fetched separately ([WEIGHTS.md](WEIGHTS.md)), and reports record which weights were used.

**What a metric needs** decides which ones an experiment can report:

| Needs | Meaning |
|---|---|
| paired GT | the real frame of the same moment, same view (held-out frames or cameras) |
| identity ref | any photo of the avatar's person |
| driver | the video that drove the avatar (cross-reenactment: no ground truth exists) |
| audio | the speech the avatar should be saying |
| scan / mesh seq | a ground-truth 3D scan, or vertex sequences in the avatar's topology |
| landmarks / params | annotated landmarks, or true pose / expression / gaze |
| real set | an unpaired set of real images or videos |
| none | the output alone |

| Question | Module |
|---|---|
| [Does it reproduce the real frame?](#appearance) | `appearance`, `regions` |
| [Does it still look like the person?](#identity) | `identity` |
| [Does it do what it's driven to do?](#control) | `control` |
| [Does the mouth match the speech?](#speech) | `speech` |
| [Does it hold up in motion?](#temporal) | `temporal` |
| [Does it move like a person?](#motion-dynamics) | `dynamics` |
| [Is the 3D shape right?](#geometry) | `geometry` |
| [Does it look real?](#realism) | `realism` |
| [Is the capture right?](#tracking) | `tracking` |
| [Can it be used?](#efficiency) | `efficiency` |
| [How sure is the number?](#statistics) | `summarize`, `paired_bootstrap` |

---

## Appearance

*Does the avatar reproduce the real frame?* Self-reenactment on held-out frames, novel views on held-out
cameras, relighting against held-out lighting. All need **paired GT**; all take an optional `mask`.

| Metric | Direction | Call |
|---|---|---|
| PSNR (dB) | ↑ | `appearance.psnr(pred, gt, mask)` |
| SSIM | ↑ | `appearance.ssim(pred, gt, mask)`, map: `appearance.ssim_map` |
| MS-SSIM | ↑ | `appearance.ms_ssim(pred, gt)` |
| LPIPS† | ↓ | `appearance.lpips(pred, gt, mask, net="alex" \| "vgg")` |
| DISTS† | ↓ | `appearance.dists(pred, gt)` |
| L1, MSE | ↓ | `appearance.l1`, `appearance.mse` |
| per region | | `appearance.by_region(metric, pred, gt, regions.from_landmarks(...))` |
| Oral LPIPS† | ↓ | `appearance.oral_lpips(pred, gt, gt_landmarks, net="alex" \| "vgg")` |

- **PSNR** is `10 log10(range² / MSE)` over the masked pixels (all channels). Identical images give `inf`, as
  in scikit-image; `max_db=100` caps it, and the protocols do, so a mean over frames stays finite.
- **SSIM** follows Wang et al. 2004: Gaussian window σ 1.5 (11 × 11), K1 0.01, K2 0.03, reflected borders.
  The map equals scikit-image's; the mean differs from scikit-image's only because scikit-image drops a
  5-pixel border before averaging.
- **LPIPS** (Zhang et al. 2018, v0.1) is the most widely used perceptual score for avatars. `vgg` is common in
  avatar work, `alex` is the authors' default for evaluation; say which. With a mask it is the mean of LPIPS's
  spatial map inside the mask, so the network still sees context. Tools that black out the background before
  scoring get different numbers.
- **MS-SSIM** (Wang et al. 2003) is SSIM over five scales, so coarse structure counts as well as fine
  detail; it equals `pytorch_msssim.ms_ssim` (11-tap window without padding, its scale weights). Images must be
  larger than 160 pixels on each side.
- **DISTS** (Ding et al. 2020) compares VGG16† feature statistics instead of feature positions, so it
  tolerates texture that is plausible but not pixel-aligned (hair, skin pores, teeth resampled by a neural
  renderer) while still punishing blur and structural errors. Use it alongside LPIPS when outputs are sharp but
  not pixel-exact.
- **Regions.** Avatars fail in specific places: the mouth interior and teeth, the eyes. `regions.from_landmarks`
  builds face, mouth, mouth-interior and eye masks from ground-truth landmarks (MediaPipe 478 or 68-point), so
  every method is measured on the same pixels. `pixels=-3` shrinks them off silhouette edges. A mouth-interior
  mask is empty when the mouth is closed; protocols skip those frames for that region instead of scoring 0.
- **Oral LPIPS** scores lips, teeth and tongue on a fixed box instead of a mask. The box (`regions.mouth_box`)
  is a square centred on the mean of the lip landmarks, one outer-eye-corner distance wide
  (`MOUTH_BOX_SCALE = 1`); both images are resampled from it to 128 × 128 (bilinear, zeros outside the image)
  and LPIPS runs on the whole crop. Papers that report a mouth-crop LPIPS don't publish their box, so this
  geometry is ours: compare only numbers made with it, and pass the ground truth's landmarks so every method
  is cropped the same way.

## Identity

*Does it still look like the person?* Cosine similarity of ArcFace† embeddings (insightface `buffalo_l`,
IResNet-50); 1 is identical, unrelated people score around 0.

| Metric | Needs | Direction | Call |
|---|---|---|---|
| CSIM | identity ref | ↑ | `identity.csim(identity.embed(outputs), identity.embed(photo))` |
| Identity drift | none | ↑ | `identity.drift(embeddings)`: each frame against the first |
| Cross-view identity | none | ↑ | `identity.cross_view(embeddings)`: mean over pairs of views |
| CSIM, other alignments | identity ref | ↑ | `identity.embed(images, alignment="arcface-128" \| "multipose" \| "box")` |
| 3DMM identity similarity† | identity ref | ↑ | `identity.csim(identity.embed_3dmm(outputs), identity.embed_3dmm(photo))` |

- `identity.embed` aligns faces the way insightface does (five keypoints onto the 112 × 112 template), finding
  the keypoints with the MediaPipe judge unless you pass them.
- On INSTA frames of one person, frames a few apart score 0.86–0.99 and frames far apart in the sequence
  0.66–0.93 (pose and expression lower it); a photo of a different person scores 0.06.
- **Alignment changes CSIM.** Codebases cut the face out differently before ArcFace, and the score moves with
  it. `alignment` reproduces the insightface conventions: `"arcface"` (`norm_crop`, the default and what the
  model was trained on), `"arcface-128"` (the 128-pixel template, 8 px shift, resized to 112: a looser crop),
  `"multipose"` (insightface's older five pose templates, best fit per face) and `"box"` (a plain square,
  2 × the keypoints' extent, no rotation). On INSTA frames of one person, near / far / far frames and another
  person score 0.97 / 0.72 / 0.87 / −0.01 with `arcface`, 0.95 / 0.68 / 0.83 / −0.04 with `arcface-128`,
  0.97 / 0.74 / 0.88 / −0.01 with `multipose` and 0.92 / 0.61 / 0.67 / 0.07 with `box`. Report the alignment.
- **3DMM identity** is the cosine similarity of the 80 identity coefficients Deep3DFaceRecon† (Deng et al.
  2019, the PyTorch release) regresses, with its own alignment (five keypoints, its least-squares
  orthographic fit, 224 × 224 crop). It measures face *shape* identity, not appearance, and separates people
  less sharply than ArcFace: on the same frames 0.97 near, 0.42–0.79 far, 0.31 for another person.
- The ArcFace weights are **non-commercial research only**; Deep3DFaceRecon's are research only (BFM 2009).

## Control

*Does it do what it's driven to do?* The cross-reenactment table: the motion comes from someone else, so the
output and the driving frame are both read by the same judge and the readings compared. Needs a **driver**
(or **paired GT** in self-reenactment). The judge is MediaPipe Face Landmarker†.

| Metric | Direction | Call |
|---|---|---|
| AED, average expression distance | ↓ | `control.expression_distance(blendshapes_a, blendshapes_b)` |
| APD, average pose distance (°) | ↓ | `control.rotation_angle(R_a, R_b)` |
| AGD, average gaze distance | ↓ | `control.gaze_distance(control.gaze(a), control.gaze(b))` |
| AKD, average keypoint distance (px) | ↓ | `control.keypoint_distance(landmarks_a, landmarks_b)` |
| all four from images | | `control.compare_faces(*control.read([output, driver]))` |
| Landmark adherence (NME) | ↓ | `control.landmark_adherence(output_lms, driver_lms)` |

- **AED** is the mean absolute difference of MediaPipe's 51 expression blendshapes; **APD** the geodesic
  angle between head rotations.
- **Name clash.** Other tools often compute AED/APD on 3DMM coefficients from their own reconstruction
  network, and FOMM's "AED" means an *identity* distance. Compare numbers only within one judge and definition.
- **AGD is a proxy.** It is the distance between gaze directions implied by the eight `eyeLook*` blendshapes,
  not an angle. On real frames it follows the iris and flips under mirroring, so it ranks methods; it has no
  unit of degrees.
- **Landmark adherence** is the NME between the output's and the driver's 2D landmarks (same judge, MediaPipe
  478 or 68-point), normalised by the driver's outer-eye-corner distance. By default the output is first
  fitted onto the driver by a least-squares similarity over all landmarks, so framing and head size don't
  count. In cross-reenactment the two faces differ in shape, so pass both neutral frames
  (`output_neutral=`, `driver_neutral=`): then it compares each face's *displacement* from its own neutral, i.e.
  whether the expression and motion were transferred. `regions=` gives one value per landmark group.
- When a ground truth exists (synthetic data, mocap), compare known parameters directly with
  `expression_distance` and `rotation_angle`.
- `control.read` takes a list of *images* (one reading each) and `compare_faces` one pair, so
  `compare_faces(*control.read([output, driver]))` scores a single frame pair; for videos, loop over frames
  (as `cross-reenact-v1` does) rather than passing two clips.

## Speech

*Does the mouth match what is said?* Talking avatars in video or as 3D meshes.

| Metric | Needs | Direction | Call |
|---|---|---|---|
| LSE-D† | audio | ↓ | `speech.sync(face_frames, audio, rate).distance` |
| LSE-C† | audio | ↑ | `speech.sync(...).confidence` |
| AV offset† (frames) | audio | 0 | `speech.sync(...).offset` |
| LMD (px) | paired GT | ↓ | `speech.landmark_distance(mouth_lms, gt_mouth_lms)` |
| LVE | mesh seq | ↓ | `speech.lip_vertex_error(pred, gt, lip_vertex_ids)` |
| FDD | mesh seq | ↓ | `speech.fdd(pred, gt, template, upper_face_ids)` |
| LipScore† | paired GT | ↑ | `speech.lipscore(pred_frames, gt_frames)` |
| AVS_u† | audio | ↑ | `speech.avhubert_sync(frames, audio)["avs_u"]` |
| AVS_m†, AVS_v† | audio, paired GT | ↑ | `speech.avhubert_sync(frames, audio, gt=gt_frames)` |

- **LSE-D / LSE-C** follow the Wav2Lip evaluation with SyncNet†: 5-frame video windows against 20-step MFCC
  windows, offsets searched over ±15 frames. LSE-D is the smallest mean embedding distance, LSE-C the median
  minus the smallest. Video must be 25 fps, audio 16 kHz mono (`speech.read_wav`). On syncnet_python's demo
  clip this gives offset 3, LSE-D 5.352, LSE-C 10.09; the published output is 3, 5.353, 10.02.
- SyncNet expects face crops: `speech.crop_faces` cuts them with syncnet_python's geometry around MediaPipe's
  face box (the original pipeline uses the S3FD detector).
- **LipScore** (KeyFace / KeySync, Bigata et al. 2025) asks whether a lip reader sees the same speech in the
  output as in the real video: the per-frame cosine similarity of the Auto-AVSR visual encoder's features
  (Conformer, `vsr_trlrs2lrs3vox2avsp_base`) of the two videos, averaged over frames. Mouth crops follow
  KeyFace's code: 68-point landmarks (MediaPipe stand-ins by default; pass your own), a similarity onto
  Auto-AVSR's mean face from 8 stable points, a 96 × 96 patch around the lips, centre 88, grey. Videos must
  have the same length, at 25 fps. A clip against itself scores 1; shifted by 5 frames, about 0.4.
- **AVS_u, AVS_m, AVS_v** (Yaman et al. 2024) use AV-HuBERT† (Large, LRS3 + VoxCeleb2, fine-tuned for lip
  reading on LRS3) as a lip-sync expert: cosine similarity of its final transformer features, per frame,
  averaged. AVS_u compares the output's lips alone with the audio alone, so it needs no ground truth; AVS_m
  compares output lips + audio with ground-truth lips + the same audio; AVS_v the output's lips with the
  ground truth's. The paper gives the formulas but no code: the model inputs follow AV-HuBERT's own
  preparation (its mouth alignment, 88 × 88 grey crops; 26 log filterbanks, 4 stacked per frame, layer-normed)
  and the per-frame averaging is ours. AVS_u values are low in absolute terms (≈0.5 in the paper); compare
  methods, not against 1.
- **LVE** (FaceFormer, CodeTalker): per frame the largest lip-vertex error, averaged over frames; squared L2
  by default, as their code computes it. **FDD** (CodeTalker): how much the variation over time of upper-face
  motion differs between ground truth and prediction. Lip and upper-face vertex indices are inputs, since they
  come with each dataset's licence. FDD keeps CodeTalker's sign (ground truth minus prediction), so a method
  that *overshoots* upper-face motion goes negative and would rank best under "lower is better"; when
  predictions might over-move, compare |FDD| rather than the signed value.

## Temporal

*Does it hold up in motion?*

| Metric | Needs | Direction | Call |
|---|---|---|---|
| Jitter | none | ↓ | `temporal.jitter(tracked_points, fps)`: mean acceleration |
| Flicker† (warping error) | none, or paired GT for the motion | ↓ | `temporal.flicker(frames, reference=gt)` |
| tLP† | paired GT | ↓ | `temporal.tlp(pred_video, gt_video)` |
| FVD† | real set (videos) | ↓ | `temporal.fvd(temporal.fvd_features(clips), temporal.fvd_features(real_clips))` |

- **Flicker** (Lai et al. 2018): each frame against the previous one carried along the motion (RAFT† optical
  flow), occluded pixels masked by a forward-backward check. Take the motion from the ground truth when you
  have it, so a method can't lower its score by also getting the motion wrong. Smoothness alone also wins it:
  a static or blurred clip scores better than the real video, so read it next to a sharpness or fidelity
  metric, never alone.
- **tLP** (TecoGAN): whether the output changes between frames as much, perceptually, as the ground truth does.
- **FVD** uses StyleGAN-V's I3D† and its preprocessing (8-bit frames, the network's own resize to 224, biased
  covariance), on 16-frame clips. Like FID, it is biased at small set sizes.

## Motion dynamics

*Does it move like a person?* An avatar can be right frame by frame and still move wrongly: a frozen head,
mumbling lips, brows that never lift, jerky hands. `dynamics` describes the motion itself from 2D landmarks;
compare an output's numbers with the real video's (or the driver's, or footage of the person).

| Group | Needs | Call |
|---|---|---|
| head | none | `dynamics.head(face_lms, fps)` |
| lips, eyebrows | none | `dynamics.lips(face_lms, fps)`, `dynamics.brows(face_lms, fps)` |
| each hand | none | `dynamics.hand(hand_lms, fps)`, tracks from `dynamics.hand_tracks(frames)` |
| all at once | none | `dynamics.summary(face_lms, fps, hands=dynamics.hand_tracks(...))` |
| blink rate and duration | none | `dynamics.blinks(face_lms, fps)` |
| head-pose diversity (°) | none | `dynamics.pose_diversity([f.rotation for f in control.read(frames)])` |

For a landmark track `x_t` `(T, K, 2)` in pixels at `fps`, normalised by a per-frame scale `s_t`:

- velocity `v_t = (x_{t+1} − x_t) · fps / s`, speed `|v_t|` averaged over the K points;
- acceleration `a_t = (x_{t+1} − 2x_t + x_{t−1}) · fps² / s`, its magnitude averaged over the K points;
- each reported as mean and standard deviation over frames (`MotionStats`), in scales per second (squared
  for acceleration). `s` is the mean scale of the frames used. Frames without landmarks are NaN; a difference
  counts only if every frame it uses has them.

Groups: **head** is the rigid points (eye corners, nose bridge and tip, forehead) as they move in the image,
in outer-eye-corner distances. **Lips** and **brows** are measured after removing head motion: each frame is
fitted onto the first by a similarity on the rigid points (`dynamics.stabilise`). **Hands** use MediaPipe Hand
Landmarker†'s 21 points, scaled by the palm (wrist to middle-finger knuckle). Handedness labels follow
MediaPipe (they assume a mirrored image); they only need to be consistent within a video.

**Blinks** use the eye aspect ratio (Soukupová and Čech 2016), `EAR = (|p2 − p6| + |p3 − p5|) / (2|p1 − p4|)`,
averaged over both eyes. A frame is closed when its EAR is below 0.6 × the video's open-eye level (its 90th
percentile), so the threshold adapts to face size; a blink is a run of closed frames up to 1 s. Give it 3D
landmarks (MediaPipe's x, y, z): in 2D a turned head foreshortens the eye's width and the ratio balloons, up to
4× on INSTA's head turns, which hides blinks. In 3D it holds steady. On syncnet_python's demo clip (frontal) it
finds 11 blinks, the same 11 as MediaPipe's own eye-blink scores; on INSTA's first minute (head turns to 60°)
it finds the 12 seen by eye, where the blendshapes find 9 and 2D EAR miscounts. People blink
roughly 10–20 times a minute when talking; many avatars never blink, or blink on a timer.

**Head-pose diversity** is the standard deviation over time of yaw, pitch and roll (degrees, from MediaPipe's
head rotation), the spread SadTalker reports as "Diversity" with a different head-pose network. Compare it
with the real video's: too low is a frozen head, too high a wobbly one.

There is no reference implementation for these: the definitions above are the specification, and the tests
check them on synthetic motion with known answers (constant velocity, sinusoids, head motion that must not
leak into the lips).

## Geometry

*Is the 3D shape right, and is the avatar one consistent object across views?*

| Metric | Needs | Direction | Call |
|---|---|---|---|
| Scan-to-mesh error (NoW-style) | scan + landmarks | ↓ | `geometry.scan_to_mesh(scan, verts, faces, scan_lms, mesh_lms).stats` |
| Per-region scan error | scan + region labels | ↓ | `geometry.scan_region_errors(...)` |
| Chamfer, F-score@τ | scan | ↓, ↑ | `geometry.chamfer(a, b)`, `geometry.fscore(pred, gt, tau)` |
| Point-to-surface distance | mesh | ↓ | `geometry.point_to_surface(points, verts, faces)` |
| Normal consistency | scan | ↑ | `geometry.normal_consistency(pa, na, pb, nb)` |
| Vertex-to-vertex | mesh seq | ↓ | `geometry.vertex_to_vertex(pred, gt)` |
| Depth AbsRel, RMSE, δ<1.25ᵏ | paired depth | ↓, ↓, ↑ | `geometry.depth_errors(pred, gt, align=...)` |
| Normal angular error (°) | paired normals | ↓ | `geometry.normal_errors(pred, gt, mask)` |
| Multi-view consistency | none | L1 ↓, PSNR ↑ | `geometry.multiview_consistency(img_a, img_b, depth_a, K_a, K_b, a_to_b)` |

- **Scan-to-mesh** follows NoW's procedure: align the prediction to the scan on landmarks (similarity), refine
  with point-to-plane ICP (scale included), then measure each scan point's distance to the aligned surface;
  report median, mean and std. Agreement with the official NoW tool is not verified yet (its data is gated), so
  call it NoW-style.
- **Chamfer** is `mean(d(a→b)) + mean(d(b→a))`; `squared=True` follows PyTorch3D's default definition (not tested against it). Implementations disagree on
  squared vs not and sum vs mean: always state it.
- **Depth**: `align="none"` for metric depth, `"scale"` for median scaling, `"scale_shift"` for least-squares
  scale and shift (how relative, MiDaS-style depth is evaluated).
- **Multi-view consistency** warps view B into view A with the avatar's own depth and compares them over pixels
  both views see. It needs no ground truth: it tests whether the avatar is one 3D object rather than a set of
  view-dependent 2D guesses.
- Building blocks: `umeyama`, `icp`, `closest_points_on_mesh`, `vertex_normals`, `reproject`. Point-to-surface
  is exact; 50k points against a 20k-face mesh take a few seconds on a laptop CPU.

## Realism

*Does a set of outputs look like real data?* For cross-reenactment and generative avatars, where no paired
ground truth exists. These compare **sets**, so they give one number per run, without a confidence interval.

| Metric | Needs | Direction | Call |
|---|---|---|---|
| FID† | real set | ↓ | `realism.frechet_distance(realism.features(outputs), realism.features(real))` |
| KID† | real set | ↓ | `realism.kernel_inception_distance(f_out, f_real)` |
| CMMD† | real set | ↓ | `realism.cmmd(realism.features(outputs, "clip"), realism.features(real, "clip"))` |
| E-FID† | real set | ↓ | `realism.frechet_distance(realism.expression_features(outputs), realism.expression_features(real))` |
| CPBD sharpness | none | ↑ | `realism.cpbd(face_crops)`: one value per image |

- **FID** uses the FID Inception network (identical to pytorch-fid's). Inputs are resized to 299 the
  pytorch-fid way by default, or with antialiasing (`resize="antialias"`, close to clean-fid). State which.
- **KID** is the unbiased MMD with a cubic kernel, averaged over random subsets. Prefer it at the few hundred
  images a typical avatar test set has: FID is strongly biased at small sizes (100+ even for perfect outputs at a
  handful of images).
- **CMMD** (Jayasumana et al. 2024) is MMD with a Gaussian kernel on CLIP ViT-L/14@336† embeddings, with
  Google's reference kernel and preprocessing.
- **E-FID** (as Hallo, EchoMimic and Loopy report it) is the Fréchet distance between the 64 expression
  coefficients Deep3DFaceRecon† regresses for the outputs and for real frames: whether the avatar's
  *expressions* are distributed like real ones, independent of rendering quality. Two halves of one real INSTA
  video score 3.7; two interleaved samples of the same frames 0.03. With 64 dimensions it needs at least a
  few hundred frames per set to be stable.
- **CPBD** (Narvekar and Karam 2011) is a no-reference sharpness score: the share of edges whose width a viewer
  would not notice as blur. Talking-head papers (MakeItTalk, SadTalker and many since) report it because
  generated faces are often soft. It equals the `cpbd` package on the same 8-bit grey image; only whole 64 × 64
  blocks count, so score face crops of the same size for every method. Needs `likeness-metrics[sharpness]`.
  Like any edge-based sharpness score it mistakes noise and compression artifacts for detail: heavy noise can
  score many times a clean frame. Read it only alongside a reference metric, never as quality on its own.
- Compare methods only on the same number of images.

## Tracking

*Is the avatar's input right?* Avatars are only as good as the tracked pose, expression and cameras they are
trained on.

| Metric | Needs | Direction | Call |
|---|---|---|---|
| NME | landmarks | ↓ | `tracking.nme(pred, gt, tracking.interocular(gt))` or `norm="bbox"` |
| NME per region | landmarks | ↓ | `tracking.nme_by_region(pred, gt, "bbox")` |
| AUC@τ, failure rate@τ | landmarks | ↑, ↓ | `tracking.auc(errors, 0.08)`, `tracking.failure_rate(errors, 0.08)` |
| Reprojection error (px) | none | ↓ | `tracking.reprojection_error(points3d, lms2d, K, world_to_camera)` |
| Pose / expression jitter | none | ↓ | `temporal.jitter(params[:, None])` for parameters `(T, P)` |

- The NME normaliser is always explicit, because it is the main reason NME numbers disagree between tools:
  outer eye corners (300W), pupils, or the bounding box.
- Reprojection error is a self-consistency check of tracking and cameras, only as good as the 2D detector.

## Efficiency

*Can it be used?*

| Measure | Call |
|---|---|
| Render latency (mean, p50, p95 ms) and FPS | `efficiency.time_fn(lambda: render(...), device="cuda")` |
| Peak memory | `efficiency.peak_memory(fn, device=...)` (exact on CUDA, a lower bound on MPS, `None` on CPU) |
| Model size | `efficiency.parameter_count(model)`, `efficiency.size_on_disk(path)` |

Timings synchronise the device around every call. Report the device (`efficiency.device_name`) and resolution
with every number.

## Statistics

*How sure is the number?* Avatar test sets are small: a few hundred frames of a few subjects. A 0.2 dB gain
can be noise.

- `summarize(values)` gives the mean, std, median, range and a 95% bootstrap confidence interval of the mean
  (10,000 resamples, seeded, so the interval is reproducible). NaN values raise instead of being dropped.
- `paired_bootstrap(a, b)` compares two methods on the **same** samples: the mean difference, its interval
  and a two-sided p-value. Pairing removes the per-frame difficulty both methods share, so it detects much
  smaller real differences than comparing two separate intervals.
- Protocol reports keep every sample's score, so these can be computed later from the JSON
  (`likeness-metrics compare a.json b.json`).
