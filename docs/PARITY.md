# Parity

Every metric that has an established implementation is tested against it. This page lists what each one is
compared with, how closely it agrees, and the test that checks it. Tolerances are for float64 on the CPU unless
stated; MPS runs in float32 and is tested with looser tolerances.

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
| Fréchet distance | `scipy.linalg.sqrtm` formula (pytorch-fid's) | rel. 1e-10 | `test_v02_metrics.py` |
| KID | clean-fid / StyleGAN2-ADA formula | rel. 1e-10 | `test_v02_metrics.py` |
| CMMD | Google's reference kernel (sigma 10, scale 1000, biased) | rel. 1e-10 | `test_v02_metrics.py` |
| MFCC | `python_speech_features.mfcc` defaults | 1e-11 | `test_speech.py` |
| SyncNet | syncnet_python `SyncNetModel.S` | weights load with every key; demo clip: offset 3 (3), LSE-D 5.352 (5.353), LSE-C 10.09 (10.02) | `test_speech.py` |
| LVE, FDD | CodeTalker's evaluation formulas | 1e-12 | `test_speech.py` |
| Point-to-triangle distance | independent plane-projection / edge formula | 1e-10; pruned search identical to brute force | `test_geometry_v04.py` |
| Nearest neighbours | `scipy.spatial.cKDTree` | 1e-12 | `test_geometry.py` |
| Umeyama alignment | known similarity transforms | 1e-10 | `test_geometry.py` |

The SyncNet numbers in brackets are syncnet_python's published demo output. The remaining 0.07 in confidence
does not come from image decoding (OpenCV-decoded frames give the same result); the likeliest cause is the
ffmpeg build used to extract the audio.

## Follows the reference's procedure, not checked number for number

| Component | What matches | What may differ |
|---|---|---|
| FVD | StyleGAN-V's own TorchScript I3D; its 8-bit quantisation, rescale and bilinear resize to 224; biased covariance | StyleGAN-V samples each real clip from a random offset; `talking-video-v1` uses consecutive 16-frame clips |
| CMMD preprocessing | centre crop to a square, bicubic resize to 336, CLIP normalisation | torch's antialiased bicubic instead of PIL's |
| Inception `resize="antialias"` | antialiased bicubic in the spirit of clean-fid | not clean-fid's exact PIL resize |
| LSE face crops | syncnet_python's crop geometry and box smoothing | boxes from MediaPipe landmarks, not the S3FD detector |
| AGD gaze proxy | — (no reference: a proxy) | on INSTA frames, mirroring the image flips its horizontal component (tested: correlation below −0.8); blendshape scores, not degrees |
| Flicker | Lai et al. 2018 warping error, Sundaram et al. occlusion check | flow from torchvision RAFT rather than the paper's FlowNet2 |

## Not verified yet

| Component | Why |
|---|---|
| `scan-to-mesh-v1` vs the official NoW evaluation | NoW's data is gated; its tool also crops scans its own way. Named NoW-*style* until checked. |
| `scan_region_errors` vs REALY | REALY's region definitions, alignment and normalised error differ in detail. |
| `insta-heldout-v1` vs published INSTA results | needs renders from trained avatars, and published numbers vary in background, crop and LPIPS backbone. |
| Dataset protocols for NeRSemble, HDTF, VOCASET | need the datasets' layouts and splits. |
