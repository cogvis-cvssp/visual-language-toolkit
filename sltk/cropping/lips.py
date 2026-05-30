"""Lip/mouth region cropping from MediaPipe Face Mesh landmarks.

Provides lip-specific landmark constants and convenience functions that
compose the generic ROI utilities in :mod:`sltk.cropping.roi`.

Standalone usage (data-loading pipelines)::

    from sltk.cropping import crop_lips_from_video

    crops, indices, bboxes = crop_lips_from_video("video.mp4")

From pre-computed landmarks::

    from sltk.cropping import crop_lips_from_landmarks, LipCropConfig

    cfg = LipCropConfig(output_size=96, padding_scale=1.5)
    crops = crop_lips_from_landmarks(images, face_landmarks, config=cfg)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sltk.cropping.roi import crop_roi_batched, landmarks_to_bboxes

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MediaPipe Face Mesh lip landmark indices (478-landmark model)
# Reference: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
# ---------------------------------------------------------------------------

OUTER_LIP_INDICES: tuple[int, ...] = (
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    409,
    270,
    269,
    267,
    0,
    37,
    39,
    40,
    185,
)
"""Outer lip contour landmark indices in MediaPipe Face Mesh."""

INNER_LIP_INDICES: tuple[int, ...] = (
    78,
    95,
    88,
    178,
    87,
    14,
    317,
    402,
    318,
    324,
    308,
    415,
    310,
    311,
    312,
    13,
    82,
    81,
    80,
    191,
)
"""Inner lip contour landmark indices in MediaPipe Face Mesh."""

ALL_LIP_INDICES: tuple[int, ...] = OUTER_LIP_INDICES + INNER_LIP_INDICES
"""Combined outer + inner lip landmark indices."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class LipCropConfig:
    """Configuration for lip region cropping.

    Attributes:
        output_size: Side length of the square output crop in pixels.
        padding_scale: Multiplicative factor around the lip bounding box
            (1.0 = tight, 1.5 = 50 % padding).
    """

    output_size: int = 96
    padding_scale: float = 1.5


# ---------------------------------------------------------------------------
# Landmark helpers
# ---------------------------------------------------------------------------


def extract_lip_landmarks(
    face_landmarks: torch.Tensor,
    indices: tuple[int, ...] = ALL_LIP_INDICES,
) -> torch.Tensor:
    """Index into full face landmarks to extract the lip subset.

    Args:
        face_landmarks: ``(B, L, 2)`` where *L* >= 468 (MediaPipe Face Mesh).
        indices: Landmark indices to extract.

    Returns:
        ``(B, len(indices), 2)`` lip landmarks.
    """
    idx = torch.tensor(indices, dtype=torch.long, device=face_landmarks.device)
    return face_landmarks[:, idx, :]


# ---------------------------------------------------------------------------
# High-level crop functions
# ---------------------------------------------------------------------------


def crop_lips_from_landmarks(
    images: torch.Tensor,
    face_landmarks: torch.Tensor,
    config: LipCropConfig | None = None,
) -> torch.Tensor:
    """Crop lip regions using pre-computed face landmarks.

    Composes :func:`extract_lip_landmarks`, :func:`~sltk.cropping.roi.landmarks_to_bboxes`,
    and :func:`~sltk.cropping.roi.crop_roi_batched`.

    Args:
        images: ``(B, C, H, W)`` float32 images.
        face_landmarks: ``(B, L, 2)`` pixel-coordinate face landmarks where
            *L* >= 468 (MediaPipe Face Mesh).
        config: Crop configuration.  Uses defaults if ``None``.

    Returns:
        ``(B, C, output_size, output_size)`` lip crops.
    """
    if config is None:
        config = LipCropConfig()

    lip_lm = extract_lip_landmarks(face_landmarks)
    bboxes = landmarks_to_bboxes(lip_lm)
    return crop_roi_batched(images, bboxes, config.output_size, config.padding_scale)


def crop_lips_from_video(
    video_path: str | Path,
    output_size: int = 96,
    padding_scale: float = 1.5,
    batch_size: int = 32,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detect face landmarks and crop lip regions for an entire video.

    This is a self-contained convenience function for data-loading pipelines.
    It internally uses MediaPipe FaceLandmarker for detection — no extraction
    pipeline setup required.

    Args:
        video_path: Path to a video file (any format supported by OpenCV).
        output_size: Side length of the square lip crop.
        padding_scale: Bounding-box expansion factor.
        batch_size: Frames processed per GPU/CPU batch.
        device: Torch device string (``"cpu"`` or ``"cuda:0"``).

    Returns:
        Tuple of ``(crops, frame_indices, bboxes)`` where:

        - **crops**: ``(T_det, 3, output_size, output_size)`` float32 array.
        - **frame_indices**: ``(T_det,)`` int32 array of source frame indices.
        - **bboxes**: ``(T_det, 4)`` float32 lip bounding boxes
          ``[x_min, y_min, x_max, y_max]``.
    """
    import cv2

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # --- Read frames ---
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frames_rgb: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not frames_rgb:
        return (
            np.empty((0, 3, output_size, output_size), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 4), dtype=np.float32),
        )

    H, W = frames_rgb[0].shape[:2]

    # --- Detect face landmarks per frame ---
    detector = _init_face_landmarker()
    all_landmarks: list[tuple[int, np.ndarray]] = []  # (frame_idx, (L, 2))

    for i, frame in enumerate(frames_rgb):
        lms = _detect_face_landmarks(detector, frame, H, W)
        if lms is not None:
            all_landmarks.append((i, lms))

    _close_face_landmarker(detector)

    if not all_landmarks:
        return (
            np.empty((0, 3, output_size, output_size), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 4), dtype=np.float32),
        )

    # --- Batch crop ---
    config = LipCropConfig(output_size=output_size, padding_scale=padding_scale)
    torch_device = torch.device(device)

    all_crops: list[torch.Tensor] = []
    all_bboxes: list[torch.Tensor] = []
    frame_indices: list[int] = []

    for start in range(0, len(all_landmarks), batch_size):
        batch = all_landmarks[start : start + batch_size]

        batch_indices = [idx for idx, _ in batch]
        batch_lms = torch.tensor(
            np.stack([lm for _, lm in batch]),
            dtype=torch.float32,
            device=torch_device,
        )
        batch_images = torch.tensor(
            np.stack([frames_rgb[idx] for idx in batch_indices]),
            dtype=torch.float32,
            device=torch_device,
        ).permute(
            0, 3, 1, 2
        )  # (B, 3, H, W)

        lip_lm = extract_lip_landmarks(batch_lms)
        bboxes = landmarks_to_bboxes(lip_lm)
        crops = crop_roi_batched(batch_images, bboxes, config.output_size, config.padding_scale)

        all_crops.append(crops.cpu())
        all_bboxes.append(bboxes.cpu())
        frame_indices.extend(batch_indices)

    return (
        torch.cat(all_crops).numpy(),
        np.array(frame_indices, dtype=np.int32),
        torch.cat(all_bboxes).numpy(),
    )


# ---------------------------------------------------------------------------
# MediaPipe FaceLandmarker helpers  (internal)
# ---------------------------------------------------------------------------

_USE_TASKS_API: bool | None = None


def _has_tasks_api() -> bool:
    """Check whether MediaPipe has the ``tasks`` (new) API."""
    global _USE_TASKS_API
    if _USE_TASKS_API is None:
        import mediapipe as mp

        try:
            _ = mp.solutions.face_mesh.FaceMesh
            _USE_TASKS_API = False
        except (AttributeError, ImportError):
            _USE_TASKS_API = True
    return _USE_TASKS_API


def _init_face_landmarker():
    """Create a MediaPipe face-landmark detector.

    Prefers the legacy ``mp.solutions.face_mesh`` API.  Falls back to
    ``mp.tasks.vision.FaceLandmarker`` when the legacy API is absent.
    """
    if not _has_tasks_api():
        import mediapipe as mp

        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    import os
    import urllib.request
    from pathlib import Path as _Path

    import mediapipe as mp

    model_path = _Path.home() / ".cache" / "sltk" / "mediapipe" / "face_landmarker.task"
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/latest/"
            "face_landmarker.task"
        )
        # Download to a temp file in the same directory and atomically rename
        # on success so an interrupted download never leaves a truncated file
        # at ``model_path`` (which would poison every subsequent run).
        tmp_path = model_path.with_suffix(".task.tmp")
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(tmp_path, "wb") as fh:
                    # Stream in chunks to bound memory and avoid an indefinite
                    # blocking download with no timeout (as urlretrieve has).
                    while True:
                        chunk = response.read(1 << 16)
                        if not chunk:
                            break
                        fh.write(chunk)
            # Sanity-check: the model is ~3.7 MB; reject obviously truncated
            # downloads (e.g. an error page) before promoting into place.
            if tmp_path.stat().st_size < 1_000_000:
                raise OSError(
                    f"Downloaded face_landmarker.task is too small "
                    f"({tmp_path.stat().st_size} bytes); download likely failed"
                )
            os.replace(tmp_path, model_path)
        except BaseException:
            # Clean up the partial file on any failure (including Ctrl-C).
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            raise

    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def _close_face_landmarker(detector) -> None:
    """Close the MediaPipe detector, handling both API styles."""
    if hasattr(detector, "close"):
        detector.close()


def _detect_face_landmarks(
    detector,
    frame_rgb: np.ndarray,
    img_h: int,
    img_w: int,
) -> np.ndarray | None:
    """Run face landmark detection on a single RGB frame.

    Returns ``(L, 2)`` pixel-coordinate landmarks or ``None``.
    """
    if _has_tasks_api():
        import mediapipe as mp

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_img)
        if not result.face_landmarks:
            return None
        lms = result.face_landmarks[0]
        return np.array(
            [[lm.x * img_w, lm.y * img_h] for lm in lms],
            dtype=np.float32,
        )

    result = detector.process(frame_rgb)
    if not result.multi_face_landmarks:
        return None
    lms = result.multi_face_landmarks[0].landmark
    return np.array(
        [[lm.x * img_w, lm.y * img_h] for lm in lms],
        dtype=np.float32,
    )
