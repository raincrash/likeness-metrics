# Parity

Every metric that has an established implementation is tested against it. This page lists what each one is
compared with, how closely it agrees, and the test that checks it. Tolerances are for float64 on the CPU unless
stated; MPS runs in float32 and is tested with looser tolerances.

**Where each row runs.** CI fetches only the permissively-licensed weights, so it re-checks the rows for PSNR,
SSIM, MS-SSIM, LPIPS, DISTS, FID Inception, CLIP, Fréchet/KID/CMMD, MFCC, log filterbank, CPBD, geometry,
Umeyama and the motion closed forms on every push. The rows for ArcFace, SyncNet, Deep3DFaceRecon, Auto-AVSR
and AV-HuBERT need research-only weights (and some need an INSTA subject or a clone of the reference repo), so
they are verified on a development machine, not in CI; `pytest -rs` lists exactly what was skipped on yours.

## Matches its reference

| Component | Reference | Agreement | Test |
|---|---|---|---|
| PSNR | `skimage.metrics.peak_signal_noise_ratio` | 1e-8 dB | `test_appearance.py` |
| SSIM map | `skimage.metrics.structural_similarity(gaussian_weights=True, sigma=1.5, use_sample_covariance=False)` | 1e-9 | `test_appearance.py` |
| LPIPS alex, vgg (scores and spatial maps) | `lpips` 0.1.4, same weights | rel. 1e-5; pretrained alex and vgg rel. 1e-4 | `test_lpips.py` |
| ArcFace IResNet-50 (insightface `buffalo_l`) | onnxruntime on the same ONNX file | 1e-5 (onnxruntime runs in float32) | `test_judges.py` |
| ArcFace face alignment | `skimage` similarity estimate + bilinear warp | 1e-9 (away from the 2-pixel border) | `test_judges.py` |
| FID Inception v3 | `pytorch_fid.inception.InceptionV3`, same weights | bit-exact in float32 | `test_judges.py` |
| CLIP ViT-L/14@336 | `open_clip` ViT-L-14-336-quickgelu, same weights | 1e-5 (float32) | `test_judges.py` |
| Fréchet distance | `scipy.linalg.sqrtm` formula (pytorch-fid's) | rel. 1e-10 | `test_realism.py` |
| KID | clean-fid / StyleGAN2-ADA formula | rel. 1e-10 | `test_realism.py` |
| CMMD | Google's reference kernel (sigma 10, scale 1000, biased) | rel. 1e-10 | `test_realism.py` |
| MFCC | `python_speech_features.mfcc` defaults | 1e-11 | `test_speech.py` |
| SyncNet | syncnet_python `SyncNetModel.S` | weights load with every key; demo clip: offset 3 (3), LSE-D 5.352 (5.353), LSE-C 10.09 (10.02) | `test_speech.py` |
| LVE, FDD | CodeTalker's evaluation formulas | 1e-12 | `test_speech.py` |
| Point-to-triangle distance | independent plane-projection / edge formula | 1e-10; pruned search identical to brute force | `test_geometry.py`, `test_regressions.py` |
| Nearest neighbours | `scipy.spatial.cKDTree` | 1e-12 | `test_geometry.py` |
| Umeyama alignment | known similarity transforms | 1e-10 | `test_geometry.py` |
| Oral LPIPS | LPIPS on the same pixels cut by hand (pixel-aligned box) | rel. 1e-10 | `test_lpips.py` |
| ArcFace alignments `arcface-128`, `multipose` | insightface `estimate_norm` conventions (128 template + 8 px; mxnet multipose templates) through `skimage` | 1e-9 (away from the 2-pixel border); same template chosen | `test_judges.py` |
| Landmark adherence | `tracking.nme` after the same Umeyama fit | rel. 1e-12 | `test_control.py` |
| Motion dynamics | closed-form answers: constant velocity and missing frames (1e-9), sampled sinusoids against their analytic mean speed and acceleration (rel. 1e-3), head motion removed from lips and brows (1e-9) | as stated | `test_dynamics.py` |
| MediaPipe Hand Landmarker | the `mediapipe` tasks API on the same decoded pixels | 1e-9 px | `test_dynamics.py` |
| Deep3DFaceRecon (3DMM identity) | sicxu/Deep3DFaceRecon_pytorch `align_img` + `ReconNetWrapper`, same weights, 10 real frames | observed: crops mean abs. difference 0.0008, identity cosine 0.99995 (the test enforces < 0.002 and > 0.9999) | `test_identity.py` |
| Auto-AVSR visual encoder (LipScore) | KeyFace's `evaluation/auto_avsr` ESPnet `Encoder`, same weights | 0.0 in float64 (test: 1e-9) | `test_speech.py` |
| Log filterbank | `python_speech_features.logfbank` | 1e-13 | `test_speech.py` |
| MS-SSIM | `pytorch_msssim.ms_ssim` 1.0, its own window in float64 | 1e-12 | `test_appearance.py` |
| DISTS | the authors' `DISTS_pytorch.DISTS`, same VGG16 and alpha/beta, float64 | 1e-12 | `test_appearance.py` |
| CPBD | `cpbd` 1.0.7 (python-cpbd, a port of the authors' MATLAB code), same 8-bit grey image | 1e-12 on synthetic and real frames | `test_realism.py` |
| E-FID features | Deep3DFaceRecon expression coefficients from the reference repo's alignment and network (see the Deep3DFace row) | cosine ≥ 0.999; Fréchet distance as FID's | `test_identity.py`, `test_realism.py` |
| Blink detection | MediaPipe's eyeBlink blendshapes on syncnet_python's demo clip; blinks counted by eye on INSTA (head turns) | same 11 blinks; the 12 seen by eye | `test_dynamics.py` |
| Head-pose diversity | known rotations built from yaw, pitch, roll | 1e-9 ° | `test_dynamics.py` |
| AV-HuBERT Large (AVS_u, AVS_m, AVS_v) | facebookresearch/av_hubert `extract_finetune` under fairseq (afc77bd), same weights, SyncNet demo clip (100 frames): video only, audio only, both | 2e-6 (fairseq computes GELU and softmax in float32 even in a float64 model) | `test_speech.py` |
| AV-HuBERT audio input | av_hubert's `hubert_dataset` (logfbank, 4-frame stacking, per-frame layer norm) | 1e-6 (the reference keeps float32) | `test_speech.py` |

The SyncNet numbers in brackets are syncnet_python's published demo output. The remaining 0.07 in confidence
does not come from image decoding (OpenCV-decoded frames give the same result); the likeliest cause is the
ffmpeg build used to extract the audio.

## Follows the reference's procedure, not checked number for number

| Component | What matches | What may differ |
|---|---|---|
| FVD | StyleGAN-V's own TorchScript I3D; its 8-bit quantisation, rescale and bilinear resize to 224; biased covariance | StyleGAN-V samples each real clip from a random offset; `talking-video-v1` uses consecutive 16-frame clips |
| CMMD preprocessing | bicubic resize straight to 336 x 336 with no crop (non-square images stretch, as the reference's `jax.image.resize` does), CLIP normalisation | torch's antialiased bicubic instead of jax's |
| Inception `resize="antialias"` | antialiased bicubic in the spirit of clean-fid | not clean-fid's exact PIL resize |
| LSE face crops | syncnet_python's crop geometry and box smoothing | boxes from MediaPipe landmarks, not the S3FD detector |
| AGD gaze proxy | — (no reference: a proxy) | on INSTA frames, mirroring the image flips its horizontal component (tested: correlation below −0.8); blendshape scores, not degrees |
| Flicker | Lai et al. 2018 warping error, Sundaram et al. occlusion check | flow from torchvision RAFT rather than the paper's FlowNet2 |
| LipScore mouth crops | KeyFace's `VideoProcess` + Auto-AVSR test transform, same landmarks: 50 real frames, observed mean difference 0.004 (normalised units), encoder features cosine ≥ 0.9996 (the test enforces < 0.01 and > 0.9995) | least squares instead of OpenCV's LMedS; floating point instead of uint8; landmarks are MediaPipe stand-ins for the 68 points unless you pass your own (KeyFace uses RetinaFace + FAN) |
| AV-HuBERT mouth crops | av_hubert's `align_mouth.crop_patch` + test transform, same landmarks, demo clip: observed mean difference 0.011 (normalised units; its warp truncates to uint8, half a grey level), video features cosine ≥ 0.996 (the test enforces < 0.02 and > 0.995). AVS_u on the demo clip peaks with the audio delayed 3 frames, SyncNet's offset for it, at 0.47 | least squares (the reference too, via skimage) but floating point; landmarks are MediaPipe stand-ins for its dlib 68 points unless you pass your own. The paper publishes no code: per-frame averaging of the cosine is ours |

## Not verified yet

| Component | Why |
|---|---|
| `scan-to-mesh-v1` vs the official NoW evaluation | NoW's data is gated; its tool also crops scans its own way. Named NoW-*style* until checked. |
| `scan_region_errors` vs REALY | REALY's region definitions, alignment and normalised error differ in detail. |
| `insta-heldout-v1` vs published INSTA results | needs renders from trained avatars, and published numbers vary in background, crop and LPIPS backbone. |
| Dataset protocols for NeRSemble, HDTF, VOCASET | need the datasets' layouts and splits. |
