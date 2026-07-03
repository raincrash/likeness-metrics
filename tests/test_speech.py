"""Speech metrics. The SyncNet end-to-end checks need syncnet_python's demo clip (example.avi from
robots.ox.ac.uk/~vgg/software/lipsync/data/) as ``frames/*.jpg`` and ``audio.wav``, extracted as its demo does
(ffmpeg, 25 fps, 16 kHz mono), in ~/.cache/likeness-metrics/testdata/syncnet-demo or
$LIKENESS_METRICS_SYNC_DEMO."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import INSTA, needs_weights

from likeness_metrics import Report, cli, speech
from likeness_metrics._io import list_images, read_rgb

DEMO = Path(os.environ.get("LIKENESS_METRICS_SYNC_DEMO",
                           Path.home() / ".cache" / "likeness-metrics" / "testdata" / "syncnet-demo"))
rng = np.random.default_rng(0)


def test_mfcc_matches_python_speech_features():
    psf = pytest.importorskip("python_speech_features")
    from likeness_metrics.judges.syncnet import mfcc
    sig = rng.normal(0, 3000, 16000).astype(np.int16)
    sig[:500] = 0
    np.testing.assert_allclose(mfcc(torch.from_numpy(sig.astype(np.float64))).numpy(), psf.mfcc(sig, 16000),
                               atol=1e-11)


def test_syncnet_weights_load_exactly():
    needs_weights("syncnet-v2")
    from likeness_metrics import weights
    from likeness_metrics.judges import syncnet
    sd = torch.load(weights.path("syncnet-v2"), map_location="cpu", weights_only=True)
    ours = {k for k in syncnet.S().state_dict() if not k.endswith("num_batches_tracked")}  # newer than the file
    assert ours == set(sd)


@pytest.mark.skipif(not (DEMO / "audio.wav").exists(), reason="SyncNet demo clip not provided")
def test_sync_reproduces_syncnet_demo():
    needs_weights("syncnet-v2")
    frames = torch.stack([read_rgb(p) for p in list_images(DEMO / "frames")])
    audio, rate = speech.read_wav(DEMO / "audio.wav")
    s = speech.sync(frames, audio, rate, vshift=15)
    # syncnet_python's README: AV offset 3, min dist 5.353, confidence 10.021
    assert s.offset == 3 and s.distance == pytest.approx(5.353, abs=0.005)
    assert s.confidence == pytest.approx(10.02, abs=0.1)
    late = torch.cat([torch.zeros(640 * 4, dtype=audio.dtype), audio])[: len(audio)]
    assert speech.sync(frames, late, rate).offset == 3 - 4


def _codetalker_lve(pred, gt, lips):
    d = ((gt[:, lips] - pred[:, lips]) ** 2).sum(-1)  # (T, L)
    return d.max(1).mean()


def _codetalker_fdd(pred, gt, template, upper):
    def dyn(v):
        return (((v - template)[:, upper]) ** 2).sum(-1).std(0).mean()
    return dyn(gt) - dyn(pred)


def test_lve_fdd_match_codetalker_formulas():
    gt = rng.normal(size=(30, 50, 3))
    pred = gt + rng.normal(0, 0.1, gt.shape)
    tmpl = gt[0]
    lips, upper = np.arange(10, 20), np.arange(30, 45)
    want_lve, want_fdd = _codetalker_lve(pred, gt, lips), _codetalker_fdd(pred, gt, tmpl, upper)
    assert speech.lip_vertex_error(pred, gt, lips).item() == pytest.approx(want_lve, abs=1e-12)
    assert speech.fdd(pred, gt, tmpl, upper).item() == pytest.approx(want_fdd, abs=1e-12)
    assert speech.lip_vertex_error(gt, gt, lips).item() == 0


def test_speech_3d_protocol(tmp_path):
    (tmp_path / "pred").mkdir()
    (tmp_path / "gt").mkdir()
    for i in range(3):
        g = rng.normal(size=(20, 40, 3))
        np.save(tmp_path / "gt" / f"s{i}.npy", g)
        np.save(tmp_path / "pred" / f"s{i}.npy", g + rng.normal(0, 0.05 * (i + 1), g.shape))
    np.savetxt(tmp_path / "lips.txt", np.arange(5, 15), fmt="%d")
    np.save(tmp_path / "upper.npy", np.arange(20, 35))
    cli.main(["eval", "speech-3d", "--pred", str(tmp_path / "pred"), "--gt", str(tmp_path / "gt"),
              "--lip-vertices", str(tmp_path / "lips.txt"), "--upper-vertices", str(tmp_path / "upper.npy"),
              "--method", "m", "--out", str(tmp_path / "r.json")])
    r = Report.load(tmp_path / "r.json")
    lve = r.samples["lve"]
    assert len(lve) == 3 and lve[0] < lve[1] < lve[2]
    assert r.aggregate["lve_frames"] == pytest.approx(sum(lve) / 3)  # equal lengths: both weightings agree


def test_crop_faces():
    needs_weights("mediapipe-face-landmarker")
    pytest.importorskip("mediapipe")
    if not Path(INSTA).exists():
        pytest.skip("INSTA test data not on this machine")
    frames = torch.stack([read_rgb(Path(INSTA) / f"{i:05d}.png") for i in (0, 1, 2)])
    crops = speech.crop_faces(frames)
    assert crops.shape == (3, 224, 224, 3)


@pytest.mark.skipif(not (DEMO / "audio.wav").exists(), reason="SyncNet demo clip not provided")
def test_talking_video_protocol(tmp_path):
    needs_weights("syncnet-v2", "raft-large", "i3d-fvd", "mediapipe-face-landmarker", "vgg16", "lpips-vgg")
    pytest.importorskip("torchvision")
    pytest.importorskip("mediapipe")
    for d in ("renders/demo", "gt/demo", "audio"):
        (tmp_path / d).mkdir(parents=True)
    for f in list_images(DEMO / "frames")[:100]:
        shutil.copy(f, tmp_path / "renders/demo" / f.name)
        shutil.copy(f, tmp_path / "gt/demo" / f.name)
    shutil.copy(DEMO / "audio.wav", tmp_path / "audio/demo.wav")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    cli.main(["eval", "talking-video", "--renders", str(tmp_path / "renders"), "--audio", str(tmp_path / "audio"),
              "--gt", str(tmp_path / "gt"), "--method", "demo", "--out", str(tmp_path / "r.json"),
              "--set", "crop=none", 'lpips_net="vgg"', "--device", device])
    r = Report.load(tmp_path / "r.json")
    assert r.samples["av_offset"][0] == 3 and r.samples["lmd"][0] == pytest.approx(0, abs=1e-9)
    assert r.samples["tlp"][0] == pytest.approx(0, abs=1e-6) and r.aggregate["fvd"] == pytest.approx(0, abs=1e-2)


def test_avsr_relative_attention_is_transformer_xl():
    """ESPnet's rel_shift trick equals the direct score (q_i + u).k_j + (q_i + v).p(i - j), with p the projected
    sinusoid for relative distance i - j."""
    from likeness_metrics.judges import avsr
    torch.manual_seed(0)
    att = avsr._RelAttention(4, 32).double()
    torch.nn.init.normal_(att.pos_bias_u), torch.nn.init.normal_(att.pos_bias_v)
    t = 7
    x = torch.randn(2, t, 32, dtype=torch.float64)
    pos = avsr.rel_positions(t, 32, x)
    assert torch.allclose(pos[0, t - 1], torch.tensor([0.0, 1.0] * 16, dtype=torch.float64))  # distance 0
    q = att.linear_q(x).view(2, t, 4, 8)
    k, v = att.linear_k(x).view(2, t, 4, 8), att.linear_v(x).view(2, t, 4, 8)
    p = att.linear_pos(pos)[0].view(2 * t - 1, 4, 8)
    scores = torch.empty(2, 4, t, t, dtype=torch.float64)
    for i in range(t):
        for j in range(t):
            pij = p[t - 1 - (i - j)]
            scores[:, :, i, j] = (((q[:, i] + att.pos_bias_u) * k[:, j]).sum(-1)
                                  + ((q[:, i] + att.pos_bias_v) * pij).sum(-1)) / 8 ** 0.5
    want = att.linear_out(torch.einsum("bhij,bjhd->bihd", scores.softmax(-1), v).reshape(2, t, 32))
    np.testing.assert_allclose(att(x, pos).detach().numpy(), want.detach().numpy(), atol=1e-12)


def test_avsr_mouth_crop_on_the_mean_face_is_a_plain_cut():
    """A face already on Auto-AVSR's mean face needs no warp: the crop is the 88 x 88 centre of the 96 x 96 patch
    around the lips, in grey, normalised."""
    from likeness_metrics.judges import avsr
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(3, 256, 256, 3, generator=g, dtype=torch.float64)
    pts = torch.cat([avsr.MEAN_FACE, torch.tensor([[129.31337322587925, 157.82299634918854], [128.0, 128.0]],
                                                  dtype=torch.float64)])
    pts = pts.expand(3, 10, 2).clone()
    pts[1] = float("nan")  # missing: interpolated from its neighbours
    got = avsr.mouth_crops(frames, pts)
    y0, x0 = round(157.82299634918854 - 48) + 4, round(129.31337322587925 - 48) + 4
    cut = frames[:, y0:y0 + 88, x0:x0 + 88]
    grey = cut @ torch.tensor([0.2989, 0.587, 0.114], dtype=torch.float64)
    np.testing.assert_allclose(got[:, 0].numpy(), ((grey - 0.421) / 0.165).numpy(), atol=1e-9)


def test_avsr_weights_load_exactly():
    needs_weights("auto-avsr-vsr")
    from likeness_metrics import weights
    from likeness_metrics.judges import avsr
    sd = torch.load(weights.path("auto-avsr-vsr"), map_location="cpu", weights_only=True)
    want = {k for k in sd if k.startswith(("frontend.", "proj_encoder.", "encoder."))}
    assert set(avsr.VisualEncoder().state_dict()) == want


def _avsr_repo(monkeypatch) -> Path:
    """The LipScore reference code: keysync's ``evaluation/auto_avsr`` (antonibigata/keysync), Auto-AVSR's ESPnet
    encoder and its retinaface ``VideoProcess``."""
    repo = Path(os.environ.get("LIKENESS_METRICS_AUTOAVSR_REPO", "/nonexistent"))
    if not repo.exists():
        pytest.skip("set LIKENESS_METRICS_AUTOAVSR_REPO to keysync's evaluation/auto_avsr folder")
    monkeypatch.syspath_prepend(str(repo))
    return repo


def test_avsr_encoder_matches_reference(monkeypatch):
    needs_weights("auto-avsr-vsr")
    _avsr_repo(monkeypatch)
    from espnet.nets.pytorch_backend.transformer.encoder import Encoder

    from likeness_metrics import weights
    from likeness_metrics.judges import avsr
    sd = torch.load(weights.path("auto-avsr-vsr"), map_location="cpu", weights_only=True)
    ref = Encoder(attention_dim=768, attention_heads=12, linear_units=3072, num_blocks=12, input_layer="conv3d",
                  encoder_attn_layer_type="rel_mha", macaron_style=True, use_cnn_module=True,
                  cnn_module_kernel=31, relu_type="swish")
    # The checkpoint's newer layout -> keysync's (frontend and the 512 -> 768 projection inside the encoder).
    renamed = {("frontend." + k[9:] if k.startswith("frontend.") else "embed.0." + k[13:]
                if k.startswith("proj_encoder.") else k[8:]): v
               for k, v in sd.items() if k.startswith(("frontend.", "proj_encoder.", "encoder."))}
    ref.load_state_dict(renamed)
    ref = ref.double().eval()
    x = torch.randn(1, 20, 1, 88, 88, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = ref(x, None)[0]
    np.testing.assert_allclose(avsr.features(x[0]).numpy(), want[0].numpy(), atol=1e-9)


#: MediaPipe -> 68-point stand-ins, enough to drive the reference preparation (which uses the 8 stable points,
#: the lips 48-67 and the mean of all 68).
_MEDIAPIPE_68 = [127, 234, 93, 132, 58, 172, 136, 150, 152, 379, 365, 397, 288, 361, 323, 454, 356,
                 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 6, 197, 195, 98, 97, 2, 326, 327,
                 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
                 61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]


def _insta_frames(n: int) -> np.ndarray:
    if not Path(INSTA).exists():
        pytest.skip("set LIKENESS_METRICS_INSTA to run the real-data check")
    return np.stack([(read_rgb(p) * 255).round().to(torch.uint8).numpy() for p in list_images(INSTA)[:n]])


def test_avsr_mouth_crops_match_reference(monkeypatch):
    """Against the reference ``VideoProcess`` + test ``VideoTransform`` on 50 real frames, same landmarks. The
    reference fits with OpenCV's LMedS and rounds to uint8; the encoder features still agree to cos > 0.9995."""
    needs_weights("auto-avsr-vsr", "mediapipe-face-landmarker")
    for m in ("cv2", "skimage", "torchvision"):
        pytest.importorskip(m)
    repo = _avsr_repo(monkeypatch)
    monkeypatch.syspath_prepend(str(repo / "preparation" / "detectors" / "retinaface"))
    import torchvision.transforms as T
    from video_process import VideoProcess

    from likeness_metrics.judges import avsr
    from likeness_metrics.judges.mediapipe import Tracker
    u8 = _insta_frames(50)
    with Tracker() as tr:
        lm68 = np.stack([np.asarray(tr(f).landmarks)[:, :2] for f in u8])[:, _MEDIAPIPE_68]
    cut = torch.tensor(VideoProcess(convert_gray=False)(u8, list(lm68.copy()))).permute(0, 3, 1, 2)
    want = T.Normalize(0.421, 0.165)(T.Grayscale()(T.CenterCrop(88)(cut / 255.0))).double()  # "test" transform
    got = avsr.mouth_crops(torch.from_numpy(u8).double() / 255, avsr.points(lm68, "68"))
    assert (got - want).abs().mean() < 0.01  # normalised units: 0.0017 of the [0, 1] range
    cos = torch.nn.functional.cosine_similarity(avsr.features(got), avsr.features(want), dim=-1)
    assert cos.min() > 0.9995


def test_lipscore_on_real_frames():
    """A video against itself scores 1; against itself 5 frames later, much lower."""
    needs_weights("auto-avsr-vsr", "mediapipe-face-landmarker")
    frames = torch.from_numpy(_insta_frames(40)).double() / 255
    assert speech.lipscore(frames, frames) == pytest.approx(1.0, abs=1e-9)
    assert speech.lipscore(frames[5:], frames[:-5]) < 0.6


def test_avhubert_positional_conv_is_fairseqs_weight_normed_conv():
    from likeness_metrics.judges import avhubert
    torch.manual_seed(0)
    ours = avhubert._PosConv(32, 8, 4).double()
    torch.nn.init.normal_(ours.weight_v), torch.nn.init.normal_(ours.weight_g), torch.nn.init.normal_(ours.bias)
    import warnings
    with warnings.catch_warnings():  # the deprecated form is the one fairseq uses
        warnings.simplefilter("ignore", FutureWarning)
        conv = torch.nn.utils.weight_norm(torch.nn.Conv1d(32, 32, 8, padding=4, groups=4), dim=2).double()
    conv.weight_g.data, conv.weight_v.data, conv.bias.data = ours.weight_g.data, ours.weight_v.data, ours.bias.data
    x = torch.randn(2, 32, 11, dtype=torch.float64)
    want = torch.nn.functional.gelu(conv(x)[..., :-1])  # fairseq SamePad drops the last frame for even kernels
    np.testing.assert_allclose(ours(x).detach().numpy(), want.detach().numpy(), atol=1e-12)


def test_avhubert_attention_is_standard_multihead():
    from likeness_metrics.judges import avhubert
    torch.manual_seed(0)
    ours = avhubert._Attention(32, 4).double()
    ref = torch.nn.MultiheadAttention(32, 4, batch_first=True).double()
    ref.in_proj_weight.data = torch.cat([ours.q_proj.weight, ours.k_proj.weight, ours.v_proj.weight]).data
    ref.in_proj_bias.data = torch.cat([ours.q_proj.bias, ours.k_proj.bias, ours.v_proj.bias]).data
    ref.out_proj.weight.data, ref.out_proj.bias.data = ours.out_proj.weight.data, ours.out_proj.bias.data
    x = torch.randn(2, 9, 32, dtype=torch.float64)
    np.testing.assert_allclose(ours(x).detach().numpy(), ref(x, x, x, need_weights=False)[0].detach().numpy(),
                               atol=1e-12)


def test_logfbank_matches_python_speech_features():
    psf = pytest.importorskip("python_speech_features")
    from likeness_metrics.judges.syncnet import logfbank
    sig = rng.normal(0, 3000, 16000 + 123).astype(np.int16)
    sig[:500] = 0
    np.testing.assert_allclose(logfbank(torch.from_numpy(sig.astype(np.float64))).numpy(),
                               psf.logfbank(sig, samplerate=16000), atol=1e-13)


def test_avsr_mouth_crops_stay_88px_at_the_border():
    """A lip centre near the canvas edge must still give a full 88 x 88 crop (the centre is clamped, as the
    reference's); corner-clamping used to return truncated patches that scored silently."""
    from likeness_metrics.judges import avsr
    frames = torch.rand(3, 256, 256, 3, dtype=torch.float64)
    pts = torch.cat([avsr.MEAN_FACE.double(), torch.tensor([[2.0, 2.0], [128.0, 128.0]], dtype=torch.float64)])
    crops = avsr.mouth_crops(frames, pts.expand(3, 10, 2))
    assert crops.shape == (3, 1, 88, 88)
    assert torch.isfinite(crops).all()
    with pytest.raises(ValueError, match="scheme"):
        avsr.points(torch.zeros(1, 68, 2), scheme="Mediapipe")


def test_avhubert_audio_features_follow_its_dataset():
    """``hubert_dataset.load_feature``: logfbank, 4 frames stacked (zero-padded), cut or padded to the video,
    then a layer norm per frame."""
    psf = pytest.importorskip("python_speech_features")
    from likeness_metrics.judges import avhubert
    sig = rng.normal(0, 3000, 16000 + 123).astype(np.int16)
    fb = psf.logfbank(sig, samplerate=16000).astype(np.float32)
    fb = np.concatenate([fb, np.zeros(((-len(fb)) % 4, 26), np.float32)]).reshape(-1, 104)
    for frames in (20, len(fb) + 3):
        want = np.concatenate([fb, np.zeros((max(0, frames - len(fb)), 104), np.float32)])[:frames]
        want = torch.nn.functional.layer_norm(torch.from_numpy(want), (104,)).numpy()
        got = avhubert.audio_features(torch.from_numpy(sig.astype(np.float64)), 16000, frames)
        np.testing.assert_allclose(got.numpy(), want, atol=1e-5)


def test_avhubert_checkpoint_loader_runs_no_pickled_code(tmp_path):
    """fairseq checkpoints pickle their configs; the loader turns every non-tensor class into an inert stub."""
    import pickle

    from likeness_metrics.judges import avhubert

    class Boom:
        def __reduce__(self):
            return (os.system, ("echo pwned > " + str(tmp_path / "pwned"),))

    path = tmp_path / "ckpt.pt"
    torch.save({"cfg": Boom(), "model": {"encoder.w2v_model.layer_norm.weight": torch.ones(3)}}, path,
               pickle_module=pickle)
    assert set(avhubert.model_state(path)) == {"layer_norm.weight"}
    assert not (tmp_path / "pwned").exists()


def test_avhubert_mouth_crop_on_the_mean_face_is_a_plain_cut():
    from likeness_metrics.judges import avhubert, avsr
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(14, 256, 256, 3, generator=g, dtype=torch.float64)
    lips = [129.31337322587925, 157.82299634918854]
    pts = torch.cat([avsr.MEAN_FACE, torch.tensor([lips, [128.0, 128.0]], dtype=torch.float64)]).expand(14, 10, 2)
    got = avhubert.mouth_crops(frames, pts)
    y0, x0 = round(lips[1] - 48) + 4, round(lips[0] - 48) + 4
    grey = frames[:, y0:y0 + 88, x0:x0 + 88] @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)
    np.testing.assert_allclose(got[:, 0].numpy(), ((grey - 0.421) / 0.165).numpy(), atol=1e-9)


AVHUBERT_REF = Path(os.environ.get(
    "LIKENESS_METRICS_AVHUBERT_REFERENCE",
    Path.home() / ".cache" / "likeness-metrics" / "testdata" / "avhubert-demo" / "reference.npz"))


def _avhubert_reference():
    needs_weights("avhubert-large-vsr")
    if not AVHUBERT_REF.exists():
        pytest.skip("make the AV-HuBERT reference with scripts/avhubert_reference.py (see its docstring)")
    return np.load(AVHUBERT_REF)


def test_avhubert_features_match_the_original():
    """The original fairseq model's ``extract_finetune`` on the SyncNet demo clip (video only, audio only, both),
    same inputs, both in float64. fairseq still computes GELU and the attention softmax in float32, hence 1e-5."""
    from likeness_metrics.judges import avhubert
    ref = _avhubert_reference()
    v, a = torch.from_numpy(ref["crops"])[:, None], torch.from_numpy(ref["audio"]).double()
    for name, got in (("feats_v", avhubert.encode(v, None)), ("feats_a", avhubert.encode(None, a)),
                      ("feats_av", avhubert.encode(v, a))):
        np.testing.assert_allclose(got.numpy(), ref[name], atol=1e-5, err_msg=name)


def test_avhubert_inputs_match_the_original():
    """Our crops (same landmarks, least squares, float) and audio features against av_hubert's preparation."""
    from likeness_metrics.judges import avhubert, avsr
    ref = _avhubert_reference()
    frames = torch.from_numpy(ref["frames"]).double() / 255
    crops = avhubert.mouth_crops(frames, avsr.points(ref["landmarks"], "68"))
    diff = (crops[:, 0] - torch.from_numpy(ref["crops"])).abs()
    assert diff.mean() < 0.02  # the reference truncates its warp to uint8: half a grey level, 0.012 here
    cos = torch.nn.functional.cosine_similarity(avhubert.encode(crops, None),
                                                torch.from_numpy(ref["feats_v"]), dim=-1)
    assert cos.min() > 0.995
    audio = avhubert.audio_features(torch.from_numpy(ref["wav"]).double(), 16000, len(crops))
    np.testing.assert_allclose(audio.numpy(), ref["audio"], atol=1e-4)


def test_avhubert_sync_on_the_demo_clip():
    """syncnet_python's demo clip is 3 frames out of sync (SyncNet finds offset 3): AVS_u peaks when the audio is
    delayed by those 3 frames, near the paper's in-sync values (about 0.5). Against itself, AVS_m and AVS_v
    are 1."""
    ref = _avhubert_reference()
    frames = torch.from_numpy(ref["frames"]).double() / 255
    wav = torch.from_numpy(ref["wav"]).double()
    lm = ref["landmarks"]
    got = speech.avhubert_sync(frames, wav, gt=frames, pred_landmarks=lm, gt_landmarks=lm, scheme="68")
    assert got["avs_m"] == pytest.approx(1.0, abs=1e-9) and got["avs_v"] == pytest.approx(1.0, abs=1e-9)
    u = {s: speech.avhubert_sync(frames, torch.roll(wav, 640 * s), pred_landmarks=lm, scheme="68")["avs_u"]
         for s in (-3, 0, 3, 6)}
    assert max(u, key=u.get) == 3 and u[3] > 0.4 and u[0] == pytest.approx(got["avs_u"])
