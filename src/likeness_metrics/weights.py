"""Model weights the learned metrics need, fetched from their original sources and never shipped.

Each entry records where the file comes from, its checksum and its licence. ``fetch`` downloads into a user cache
(``$LIKENESS_METRICS_HOME``, else ``$XDG_CACHE_HOME/likeness-metrics``, else ``~/.cache/likeness-metrics``)
only after the licence is accepted, verifies the checksum, and records the acceptance next to the file.
Metrics then call ``path(name)``, which says exactly what to run when the file is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import certifi


@dataclass(frozen=True)
class Weight:
    name: str
    url: str
    licence: str
    licence_url: str
    commercial: bool | None  # None: the source doesn't say
    used_by: str
    sha256: str | None = None  # full hex digest, or a prefix (torch.hub style); None = not pinned yet
    extract: bool = False  # a zip archive, unpacked into a directory
    file: str | None = None  # local file name, when the URL doesn't end in one

    @property
    def filename(self) -> str:
        return self.file or self.url.rsplit("/", 1)[-1].split("?")[0]


_TORCHVISION = "BSD-3-Clause (torchvision); trained on ImageNet, whose terms restrict commercial use of the data"
_LPIPS = "BSD-2-Clause (richzhang/PerceptualSimilarity)"

REGISTRY: dict[str, Weight] = {w.name: w for w in [
    Weight(
        name="alexnet", url="https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        licence=_TORCHVISION, licence_url="https://github.com/pytorch/vision/blob/main/LICENSE",
        commercial=None, used_by="LPIPS (alex) backbone",
        sha256="7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    ),
    Weight(
        name="vgg16", url="https://download.pytorch.org/models/vgg16-397923af.pth",
        licence=_TORCHVISION, licence_url="https://github.com/pytorch/vision/blob/main/LICENSE",
        commercial=None, used_by="LPIPS (vgg) and DISTS backbone",
        sha256="397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    ),
    Weight(
        name="dists",
        url="https://raw.githubusercontent.com/dingkeyan93/DISTS/da720e8aba80f2addfb25400d522e630a135416d/"
            "DISTS_pytorch/weights.pt",
        licence="MIT (dingkeyan93/DISTS); used with torchvision's ImageNet VGG16 (`vgg16`)",
        licence_url="https://github.com/dingkeyan93/DISTS/blob/master/LICENSE",
        commercial=True, used_by="DISTS",
        sha256="f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218",
    ),
    Weight(
        name="lpips-alex",
        url="https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
        licence=_LPIPS, licence_url="https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE",
        commercial=True, used_by="LPIPS (alex) linear layers",
        sha256="df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    ),
    Weight(
        name="lpips-vgg",
        url="https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth",
        licence=_LPIPS, licence_url="https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE",
        commercial=True, used_by="LPIPS (vgg) linear layers",
        sha256="a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    ),
    Weight(
        name="inception-fid",
        url="https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth",
        licence="Apache-2.0 (TensorFlow FID Inception, ported by pytorch-fid)",
        licence_url="https://github.com/mseitzer/pytorch-fid/blob/master/LICENSE",
        commercial=True, used_by="FID, KID",
        sha256="6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
    ),
    Weight(
        name="arcface-buffalo-l",
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        licence="insightface pretrained models: non-commercial research use only",
        licence_url="https://github.com/deepinsight/insightface#license",
        commercial=False, used_by="identity similarity (CSIM)", extract=True,
        sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
    ),
    Weight(
        name="clip-vit-l-14-336",
        url="https://openaipublic.azureedge.net/clip/models/"
            "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
        licence="MIT (openai/CLIP)", licence_url="https://github.com/openai/CLIP/blob/main/LICENSE",
        commercial=True, used_by="CMMD",
        sha256="3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02",
    ),
    Weight(
        name="mediapipe-face-landmarker",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
            "face_landmarker.task",
        licence="Apache-2.0 (MediaPipe)", licence_url="https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE",
        commercial=True, used_by="AED, APD, AGD, AKD, LMD, face crops",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    Weight(
        name="mediapipe-hand-landmarker",
        url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/"
            "hand_landmarker.task",
        licence="Apache-2.0 (MediaPipe)", licence_url="https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE",
        commercial=True, used_by="hand motion (dynamics)",
        sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    ),
    Weight(
        name="deep3dface",
        url="https://drive.usercontent.google.com/download?id=1BlDBB4dLLrlN3cJhVL4nmrd_g6Jx6uP0&export=download"
            "&confirm=t",
        file="epoch_20.pth",
        licence="MIT code (sicxu/Deep3DFaceRecon_pytorch); weights trained with the Basel Face Model 2009 on "
                "CelebA, LFW, 300W-LP, IJB-A, LS3D-W and FFHQ, whose terms are non-commercial: research use only",
        licence_url="https://github.com/sicxu/Deep3DFaceRecon_pytorch#license",
        commercial=False, used_by="3DMM identity similarity, E-FID (Deep3DFace)",
        sha256="6d17a6b23457b521801baae583cb6a58f7238fe6721fc3d65d76407460e9149b",
    ),
    Weight(
        name="auto-avsr-vsr",
        url="https://drive.usercontent.google.com/download?id=1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_&export=download"
            "&confirm=t",
        file="vsr_trlrs2lrs3vox2avsp_base.pth",
        licence="Apache-2.0 code (mpc001/auto_avsr); model trained on LRS2, LRS3, VoxCeleb2 and AVSpeech, whose "
                "terms are research-only: research use only",
        licence_url="https://github.com/mpc001/auto_avsr#license",
        commercial=False, used_by="LipScore (Auto-AVSR lip-reading encoder)",
        sha256="fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb",
    ),
    Weight(
        name="avhubert-large-vsr",
        url="https://dl.fbaipublicfiles.com/avhubert/model/lrs3_vox/vsr/large_vox_433h.pt",
        licence="AV-HuBERT License (Meta): non-commercial research use only; AV-HuBERT Large pretrained on LRS3 "
                "and VoxCeleb2, fine-tuned for lip reading on LRS3 (433 h). 5.7 GB",
        licence_url="https://github.com/facebookresearch/av_hubert/blob/main/LICENSE",
        commercial=False, used_by="AV-HuBERT lip sync (AVS_u, AVS_m, AVS_v)",
        sha256="5d468241c4fe639a687dc1fbef7b3d4a1f139924c912de3bf773559395c5f11f",
    ),
    Weight(
        name="raft-large", url="https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
        licence="BSD-3-Clause (torchvision RAFT, trained on FlyingChairs, Things, Sintel, KITTI, HD1K)",
        licence_url="https://github.com/pytorch/vision/blob/main/LICENSE",
        commercial=None, used_by="flicker (optical flow)",
        sha256="ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",
    ),
    Weight(
        name="i3d-fvd", url="https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1",
        licence="Apache-2.0 (DeepMind Kinetics-400 I3D, TorchScript port used by StyleGAN-V's FVD)",
        licence_url="https://github.com/google-deepmind/kinetics-i3d/blob/master/LICENSE",
        commercial=True, used_by="FVD",
        sha256="bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2",
    ),
    Weight(
        name="syncnet-v2",
        url="https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
        licence="not stated by the authors (the syncnet_python code is MIT)",
        licence_url="https://github.com/joonson/syncnet_python",
        commercial=None, used_by="lip sync (LSE-C, LSE-D)",
        sha256="961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442",
    ),
]}


def home() -> Path:
    if env := os.environ.get("LIKENESS_METRICS_HOME"):
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "likeness-metrics"


def _target(w: Weight) -> Path:
    return home() / w.name / (Path(w.filename).stem if w.extract else w.filename)


def _get(name: str, registry: dict[str, Weight] | None) -> Weight:
    registry = REGISTRY if registry is None else registry  # looked up at call time
    if name not in registry:
        raise KeyError(f"unknown weights {name!r}; known: {', '.join(sorted(registry))}")
    return registry[name]


#: Weights handed out by ``path`` in this process: name -> sha256. Protocols copy it into report provenance.
USED: dict[str, str | None] = {}


def path(name: str, registry: dict[str, Weight] | None = None) -> Path:
    """Local path of fetched weights (a directory for archives). Raises with the fetch command if missing."""
    p = _target(_get(name, registry))
    if not p.exists():
        raise FileNotFoundError(f"weights {name!r} are not fetched; run: likeness-metrics weights fetch {name}")
    record = p.parent / "accepted.json"
    USED[name] = json.loads(record.read_text()).get("sha256") if record.exists() else None
    return p


def _download(url: str, part: Path, source: Path | None = None) -> str:
    """Stream the file to ``part`` and return its sha256; the caller moves it into place once verified."""
    h = hashlib.sha256()
    if source:
        reader = open(source, "rb")
    else:  # certifi's CA bundle: python.org builds of Python ship without system certificates
        ctx = ssl.create_default_context(cafile=certifi.where())
        reader = urllib.request.urlopen(url, context=ctx)  # noqa: S310 (registry URLs)
    with reader as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    return h.hexdigest()


def fetch(name: str, *, accept_licence: bool = False, allow_unpinned: bool = False,
          source: str | Path | None = None, registry: dict[str, Weight] | None = None) -> Path:
    """Download, verify and (for archives) unpack weights into the cache. Returns ``path(name)``.

    ``source``: copy from a local file you already have (a torch hub cache, an offline mirror) instead of
    downloading; it must match the pinned checksum like a download would.
    """
    w = _get(name, registry)
    if not accept_licence:
        raise PermissionError(f"{name}: licence: {w.licence} ({w.licence_url}). Accept it to fetch.")
    if w.sha256 is None and not allow_unpinned:
        raise ValueError(f"{name} has no pinned checksum yet; fetch with allow_unpinned to download and print it")
    target = _target(w)
    if target.exists():
        record = target.parent / "accepted.json"
        recorded = json.loads(record.read_text()).get("sha256") if record.exists() else None
        if recorded and (w.sha256 is None or recorded.startswith(w.sha256)):
            return target
        # no acceptance record, or the pin changed: the file is unverified, so fetch it afresh
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    download = target.parent / w.filename
    part = download.with_name(download.name + ".part")
    digest = _download(w.url, part, Path(source).expanduser() if source else None)
    if w.sha256 is not None and not digest.startswith(w.sha256):
        part.unlink()
        raise ValueError(f"{name}: checksum mismatch, got {digest}, expected {w.sha256}")
    part.replace(download)  # only a verified file ever has the final name
    if w.extract:
        tmp = target.with_name(target.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(download) as z:
            z.extractall(tmp)
        tmp.replace(target)
        download.unlink()
    (target.parent / "accepted.json").write_text(json.dumps({
        "name": name, "url": w.url, "source": str(source) if source else w.url, "sha256": digest,
        "licence": w.licence, "licence_url": w.licence_url,
        "accepted": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    return target
