"""MediaPipe as a judge. Face Landmarker: 478 landmarks, 52 blendshape scores and head pose per image. Hand
Landmarker: 21 landmarks and handedness per hand.

Runs the ``mediapipe`` package (``pip install likeness-metrics[mediapipe]``) in IMAGE mode, so every frame is
judged on its own: no temporal smoothing that would favour one method's motion over another's. Weights:
``likeness-metrics weights fetch mediapipe-face-landmarker mediapipe-hand-landmarker``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .. import weights

#: MediaPipe's blendshape categories, in output order ("_neutral" first, then ARKit names).
BLENDSHAPES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft",
    "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
#: Indices of the expression blendshapes (everything but "_neutral").
EXPRESSION = list(range(1, len(BLENDSHAPES)))


@dataclass(frozen=True)
class Face:
    """One image's result. ``landmarks``: ``(478, 3)``, x and y in pixels, z in MediaPipe's relative depth
    scaled by the image width. ``blendshapes``: ``(52,)`` scores in ``BLENDSHAPES`` order. ``rotation``:
    ``(3, 3)`` head rotation (camera from face), orthonormalised from MediaPipe's facial transformation matrix.
    """

    landmarks: torch.Tensor
    blendshapes: torch.Tensor
    rotation: torch.Tensor


def _uint8(image) -> np.ndarray:
    x = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if x.dtype != np.uint8:
        x = np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"expected one (H, W, 3) RGB image, got {x.shape}")
    return np.ascontiguousarray(x)


def _rotation(m: np.ndarray) -> torch.Tensor:
    u, _, vt = np.linalg.svd(np.asarray(m, np.float64)[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1, 1, -1]) @ vt
    return torch.from_numpy(r)


def _tasks():
    try:
        import mediapipe as mp  # noqa: PLC0415
        from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415
    except ImportError as e:
        raise ImportError("the MediaPipe judge needs: pip install 'likeness-metrics[mediapipe]'") from e
    return mp, BaseOptions, vision


class Tracker:
    """``with Tracker() as t: face = t(image)``. ``image``: ``(H, W, 3)`` uint8 or float in [0, 1]."""

    def __init__(self, min_confidence: float = 0.5):
        mp, BaseOptions, vision = _tasks()
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(weights.path("mediapipe-face-landmarker"))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True, min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        ))

    def __call__(self, image) -> Face | None:
        """The face in ``image``, or ``None`` if MediaPipe finds none."""
        rgb = _uint8(image)
        h, w = rgb.shape[:2]
        res = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        lm = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]], np.float64)
        scores = {c.category_name: c.score for c in res.face_blendshapes[0]}
        return Face(
            landmarks=torch.from_numpy(lm),
            blendshapes=torch.tensor([scores.get(n, 0.0) for n in BLENDSHAPES], dtype=torch.float64),
            rotation=_rotation(res.facial_transformation_matrixes[0]),
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass(frozen=True)
class Hand:
    """One detected hand. ``landmarks``: ``(21, 3)`` in MediaPipe's hand order (0 wrist, 4 thumb tip, 8 index
    tip, ...), x and y in pixels, z relative depth scaled by the image width. ``handedness``: ``"Left"`` or
    ``"Right"`` as MediaPipe labels it, which assumes a mirrored (selfie) image: on an unmirrored frame the
    labels are swapped. Use them to keep a hand's track consistent, not as anatomy."""

    landmarks: torch.Tensor
    handedness: str
    score: float


class HandTracker:
    """``with HandTracker() as t: hands = t(image)``: up to ``num_hands`` hands per image, best first."""

    def __init__(self, num_hands: int = 2, min_confidence: float = 0.5):
        mp, BaseOptions, vision = _tasks()
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(weights.path("mediapipe-hand-landmarker"))),
            running_mode=vision.RunningMode.IMAGE, num_hands=num_hands,
            min_hand_detection_confidence=min_confidence, min_hand_presence_confidence=min_confidence,
        ))

    def __call__(self, image) -> list[Hand]:
        rgb = _uint8(image)
        h, w = rgb.shape[:2]
        res = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        hands = [Hand(landmarks=torch.tensor([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=torch.float64),
                      handedness=side[0].category_name, score=float(side[0].score))
                 for lms, side in zip(res.hand_landmarks, res.handedness, strict=True)]
        return sorted(hands, key=lambda x: -x.score)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
