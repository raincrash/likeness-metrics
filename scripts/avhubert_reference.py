"""Reference outputs of the original AV-HuBERT (fairseq) for the parity test in tests/test_speech.py.

Runs in its own environment, not this package's: Python 3.9 with fairseq at the commit av_hubert pins
(afc77bd), plus mediapipe, opencv-python, scikit-image, python_speech_features and Pillow. It reads the SyncNet
demo clip (frames/*.jpg at 25 fps and audio.wav, as tests/test_speech.py describes), finds MediaPipe face
landmarks and maps them to 68-point stand-ins, then runs av_hubert's own code:

- ``preparation/align_mouth.py`` ``crop_patch`` for the mouth patches (its video reader swapped for the frames),
- OpenCV BGR -> grey and the test transform of ``hubert_dataset.py`` (centre 88, /255, normalise 0.421 0.165),
- ``logfbank``, the 4-frame stacker and the per-frame layer norm of ``hubert_dataset.py``,
- ``extract_finetune`` of the fine-tuned model, video only, audio only, and both, in float64.

It saves the inputs and every output to an .npz the test compares against:

    python scripts/avhubert_reference.py AV_HUBERT_CLONE CHECKPOINT DEMO_DIR FACE_LANDMARKER MEAN_FACE OUT.npz [N]

With torch >= 2.6, set ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``: fairseq's loader unpickles its own classes, which
torch now refuses by default. Do that only for the official checkpoint (check its sha256 against weights.py).
MEAN_FACE: ``20words_mean_face.npy`` from mpc001/Lipreading_using_Temporal_Convolutional_Networks
(``preprocessing/``), the file align_mouth.py asks for. N: frames to use (100).
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# MediaPipe -> 68-point stand-ins (same table as the test): the preparation uses points 33, 36, 39, 42, 45 and the
# lips 48-67.
MEDIAPIPE_68 = [127, 234, 93, 132, 58, 172, 136, 150, 152, 379, 365, 397, 288, 361, 323, 454, 356,
                70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 168, 6, 197, 195, 98, 97, 2, 326, 327,
                33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
                61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]


def landmarks(frames, model):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as det:
        out = []
        for f in frames:
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)))
            lm = r.face_landmarks[0]
            out.append(np.array([[p.x * f.shape[1], p.y * f.shape[0]] for p in lm])[MEDIAPIPE_68])
    return np.stack(out)


def main(repo, ckpt, demo, face_model, mean_face, out, n=100):
    repo, demo, n = Path(repo), Path(demo), int(n)
    sys.path[:0] = [str(repo / "avhubert"), str(repo / "avhubert" / "preparation")]  # not the repo root: its
    # empty fairseq/ submodule folder would shadow the installed fairseq
    from PIL import Image
    paths = sorted((demo / "frames").glob("*.jpg"))[:n]
    frames = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    lm = landmarks(frames, face_model)

    import align_mouth
    align_mouth.get_frame_count = lambda _: len(frames)
    align_mouth.read_video = lambda _: (f[..., ::-1].copy() for f in frames)  # BGR, as cv2 reads it
    mean_face = np.load(mean_face)
    patches = align_mouth.crop_patch("demo", [x.copy() for x in lm], mean_face, [33, 36, 39, 42, 45], (256, 256),
                                     window_margin=12, start_idx=48, stop_idx=68, crop_height=96, crop_width=96)
    grey = np.stack([cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in patches])
    import utils as custom_utils
    video = custom_utils.Compose([custom_utils.Normalize(0.0, 255.0), custom_utils.CenterCrop((88, 88)),
                                  custom_utils.Normalize(0.421, 0.165)])(grey)

    from python_speech_features import logfbank
    from scipy.io import wavfile
    rate, wav = wavfile.read(demo / "audio.wav")
    fb = logfbank(wav, samplerate=rate).astype(np.float32)
    fb = np.concatenate([fb, np.zeros(((-len(fb)) % 4, fb.shape[1]), np.float32)]).reshape(-1, 104)
    fb = np.concatenate([fb, np.zeros((max(0, len(video) - len(fb)), 104), np.float32)])[:len(video)]
    audio = F.layer_norm(torch.from_numpy(fb), (104,))

    from fairseq import checkpoint_utils, utils
    utils.import_user_module(type("A", (), {"user_dir": str(repo / "avhubert")})())
    models, _, _ = checkpoint_utils.load_model_ensemble_and_task([ckpt])
    model = models[0].encoder.w2v_model.double().eval()
    v = torch.from_numpy(video).double()[None, None]  # (B, C, T, H, W)
    a = audio.double().T[None]  # (B, F, T)
    with torch.no_grad():
        feats = {m: model.extract_finetune({"video": vv, "audio": aa})[0][0].numpy()
                 for m, vv, aa in (("v", v, None), ("a", None, a), ("av", v, a))}
    np.savez_compressed(out, frames=frames, landmarks=lm, wav=wav, crops=video.astype(np.float64),
                        audio=audio.numpy(), feats_v=feats["v"], feats_a=feats["a"], feats_av=feats["av"])


if __name__ == "__main__":
    main(*sys.argv[1:])
