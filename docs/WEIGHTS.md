# Model weights

The image, landmark, geometry and motion metrics need no weights. The learned metrics do, and those weights are
never in this repo or its package: you fetch them from their original sources, under their own licences.

```bash
likeness-metrics weights list                  # what exists, its terms, and whether you have it
likeness-metrics weights fetch inception-fid   # shows the licence, asks, downloads, verifies the checksum
```

Files go to `$LIKENESS_METRICS_HOME`, else `$XDG_CACHE_HOME/likeness-metrics`, else
`~/.cache/likeness-metrics`. Each one sits next to an `accepted.json` recording the source, the sha256 and
when you accepted the licence. For scripts and CI, `--accept-licence` skips the prompt.

## What each metric needs

| Weights | Used by | Source | Licence |
|---|---|---|---|
| `inception-fid` | FID, KID | [pytorch-fid](https://github.com/mseitzer/pytorch-fid) release (TF FID Inception) | Apache-2.0 |
| `arcface-buffalo-l` | identity similarity (CSIM) | [insightface](https://github.com/deepinsight/insightface) v0.7 release | **non-commercial research only** |
| `clip-vit-l-14-336` | CMMD | OpenAI CLIP ViT-L/14 at 336 px (TorchScript archive; only its weights are used) | MIT |
| `mediapipe-face-landmarker` | AED, APD, AGD, AKD, LMD, lip-sync face crops, face alignment for identity | [MediaPipe](https://ai.google.dev/edge/mediapipe) Face Landmarker `.task` | Apache-2.0 |
| `syncnet-v2` | lip sync (LSE-D, LSE-C, AV offset) | [syncnet_python](https://github.com/joonson/syncnet_python) (VGG, Oxford) | not stated by the authors |
| `raft-large` | flicker (optical flow) | torchvision RAFT, C+T+S+K+H weights; needs `likeness-metrics[flow]` | BSD-3 code; the training datasets' terms are unclear |
| `i3d-fvd` | FVD | StyleGAN-V's TorchScript Kinetics-400 I3D (Dropbox link from its code) | Apache-2.0 |
| `alexnet` + `lpips-alex` | LPIPS (alex) | torchvision ImageNet AlexNet; LPIPS v0.1 linear layers | BSD-3 / BSD-2; trained on ImageNet, whose terms are unclear for commercial use |
| `vgg16` + `lpips-vgg` | LPIPS (vgg) | torchvision ImageNet VGG16; LPIPS v0.1 linear layers | BSD-3 / BSD-2; trained on ImageNet, whose terms are unclear for commercial use |
| `vgg16` + `dists` | DISTS | torchvision ImageNet VGG16; DISTS alpha/beta from [dingkeyan93/DISTS](https://github.com/dingkeyan93/DISTS) | BSD-3 / MIT; trained on ImageNet, whose terms are unclear for commercial use |
| `mediapipe-hand-landmarker` | hand motion (dynamics) | [MediaPipe](https://ai.google.dev/edge/mediapipe) Hand Landmarker `.task` | Apache-2.0 |
| `deep3dface` | 3DMM identity similarity, E-FID | [Deep3DFaceRecon_pytorch](https://github.com/sicxu/Deep3DFaceRecon_pytorch) `epoch_20.pth` (Google Drive) | MIT code; weights trained with BFM 2009 and non-commercial datasets: **research only** |
| `auto-avsr-vsr` | LipScore | [Auto-AVSR](https://github.com/mpc001/auto_avsr) `vsr_trlrs2lrs3vox2avsp_base.pth` (Google Drive) | Apache-2.0 code; trained on LRS2, LRS3, VoxCeleb2, AVSpeech: **research only** |
| `avhubert-large-vsr` | AVS_u, AVS_m, AVS_v | [AV-HuBERT](https://github.com/facebookresearch/av_hubert) `large_vox_433h.pt` (5.7 GB) | [AV-HuBERT License](https://github.com/facebookresearch/av_hubert/blob/main/LICENSE): **non-commercial research only** |

Check each licence against your use before reporting numbers from it, especially in commercial work.
Reports record which weights a metric used.

Some judges need an optional extra as well: `likeness-metrics[mediapipe]` for the MediaPipe judge, and
`likeness-metrics[arcface]` (the `onnx` package) the first time ArcFace runs, to convert its ONNX graph into
a PyTorch file kept next to the weights.

AV-HuBERT's checkpoint is a fairseq file. It is read without fairseq: only its tensors are loaded, and the
configuration objects it also pickles are replaced by inert stand-ins, so no code from the file runs. The
Google Drive files (`deep3dface`, `auto-avsr-vsr`) sometimes refuse scripted downloads; fetch them in a
browser and import them with `--from`.

## Pinned checksums

Every entry should carry a pinned sha256, and `fetch` refuses a file that doesn't match. An entry that isn't
pinned yet needs `--allow-unpinned`; the command prints the digest so it can be pinned in
[`weights.py`](../src/likeness_metrics/weights.py).

## Weights you already have

Torch hub, the `lpips` package and other tools may already have the file. Import it instead of downloading;
the checksum is verified the same way:

```bash
likeness-metrics weights fetch vgg16 --from ~/.cache/torch/hub/checkpoints/vgg16-397923af.pth
likeness-metrics weights fetch lpips-vgg --from .venv/lib/python3.12/site-packages/lpips/weights/v0.1/vgg.pth
```

## Offline machines and clusters

Fetch on a machine with network access, then copy the cache folder and point `LIKENESS_METRICS_HOME` at it.
