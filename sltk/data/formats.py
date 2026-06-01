"""
Pose format loading, saving, and conversion.

Supports:
- WiLoR H5 files (MANO hand model)
- NLF/SMPL-X H5 files (full body model)
- Generic numpy files (.npy, .npz)

New formats can be registered using the @register_format decorator.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from sltk.data.core import PoseSequence
from sltk.exceptions import FeatureNotFoundError, FormatError, UnsupportedFormatError

# Format registry
_FORMAT_LOADERS: dict[str, Callable] = {}
_FORMAT_SAVERS: dict[str, Callable] = {}
_FORMAT_INFO: dict[str, dict[str, Any]] = {}


def register_format(name: str, **info):
    """
    Decorator to register a format loader/saver.

    Example:
        @register_format("my_format", num_keypoints=21, description="Custom format")
        class MyFormat:
            @staticmethod
            def load(path, fps, **kwargs) -> PoseSequence:
                ...

            @staticmethod
            def save(poses: PoseSequence, path, **kwargs):
                ...
    """

    def decorator(cls):
        if hasattr(cls, "load"):
            _FORMAT_LOADERS[name] = cls.load
        if hasattr(cls, "save"):
            _FORMAT_SAVERS[name] = cls.save
        _FORMAT_INFO[name] = info
        return cls

    return decorator


def load_poses(
    path: str | Path,
    format: str,
    fps: float,
    **kwargs: Any,
) -> PoseSequence:
    """
    Load poses from file.

    Args:
        path: Path to pose file (.h5, .npy, .npz, .pkl)
        format: Format identifier ('wilor', 'smplx', 'mediapipe')
        fps: Frames per second
        **kwargs: Format-specific arguments

    Returns:
        PoseSequence
    """
    path = Path(path)

    if format in _FORMAT_LOADERS:
        return _FORMAT_LOADERS[format](path, fps, **kwargs)

    # Try generic numpy loading as fallback
    return _load_generic(path, format, fps, **kwargs)


def save_poses(poses: PoseSequence, path: str | Path, **kwargs):
    """Save poses to file."""
    path = Path(path)

    if poses.format in _FORMAT_SAVERS:
        _FORMAT_SAVERS[poses.format](poses, path, **kwargs)
    else:
        # Generic numpy save
        _save_generic(poses, path, **kwargs)


def convert_poses(poses: PoseSequence, target_format: str) -> PoseSequence:
    """
    Convert poses to a different format.

    Currently only supports relabelling (same format family or explicit opt-in).
    Full keypoint mapping between different pose formats (e.g. MediaPipe -> SMPL-X)
    is not yet implemented.

    Args:
        poses: Source pose sequence.
        target_format: Target format string.

    Returns:
        A new PoseSequence with the target format label and copied data.

    Raises:
        NotImplementedError: If source and target formats require keypoint remapping
            (i.e. they belong to different format families).
    """
    # If same format, just return a copy
    if poses.format == target_format:
        return poses.copy()

    # Determine format families for safety check
    # Formats in the same family share keypoint layout and can be relabelled
    _FAMILY = {
        "mediapipe": "mediapipe",
        "mediapipe_holistic": "mediapipe",
        "wilor": "mano",
        "mano": "mano",
        "smplx": "smplx",
        "nlf": "smplx",
        "generic": "generic",
    }
    src_family = _FAMILY.get(poses.format, poses.format)
    tgt_family = _FAMILY.get(target_format, target_format)

    if src_family != tgt_family:
        raise NotImplementedError(
            f"Conversion from '{poses.format}' to '{target_format}' requires "
            f"keypoint remapping between format families '{src_family}' -> '{tgt_family}', "
            f"which is not yet implemented."
        )

    # Same family: safe to relabel without keypoint remapping
    return PoseSequence(
        data=poses.data.copy(),
        fps=poses.fps,
        format=target_format,
        confidence=poses.confidence.copy() if poses.confidence is not None else None,
        metadata=poses.metadata.copy(),
    )


def list_formats() -> dict[str, dict[str, Any]]:
    """List registered formats and their capabilities."""
    result = {}
    all_formats = set(_FORMAT_LOADERS.keys()) | set(_FORMAT_SAVERS.keys())

    for fmt in sorted(all_formats):
        result[fmt] = {
            "can_load": fmt in _FORMAT_LOADERS,
            "can_save": fmt in _FORMAT_SAVERS,
            **_FORMAT_INFO.get(fmt, {}),
        }

    return result


def _load_generic(path: Path, format: str, fps: float, **kwargs) -> PoseSequence:
    """Generic loader for numpy-based formats."""
    suffix = path.suffix.lower()

    if suffix == ".npy":
        data = np.load(path)
    elif suffix == ".npz":
        loaded = np.load(path)
        data = loaded.get("poses", loaded.get("data", loaded[loaded.files[0]]))
    elif suffix == ".pkl":
        # SECURITY: Pickle deserialization is disabled due to RCE vulnerability.
        # Pickle files can execute arbitrary code during deserialization.
        # Convert pickle files to .npy or .npz format instead:
        #   import pickle, numpy as np
        #   data = pickle.load(open('file.pkl', 'rb'))
        #   np.save('file.npy', data['poses'])  # or data if it's already an array
        raise UnsupportedFormatError(
            ".pkl",
            supported_formats=[".npy", ".npz", ".h5"],
        )
    else:
        raise UnsupportedFormatError(suffix, supported_formats=[".npy", ".npz", ".h5", ".pkl"])

    # Ensure 3D if needed
    if data.ndim == 2:
        # Assume (T, N*C) -> reshape to (T, N, 3) assuming 3 coords
        num_coords = 3
        if data.shape[1] % num_coords == 0:
            num_keypoints = data.shape[1] // num_coords
            data = data.reshape(data.shape[0], num_keypoints, num_coords)

    return PoseSequence(data=data, fps=fps, format=format, **kwargs)


def _save_generic(poses: PoseSequence, path: Path, **kwargs):
    """Generic saver."""
    suffix = path.suffix.lower()

    if suffix == ".npy":
        np.save(path, poses.data)
    elif suffix == ".npz":
        np.savez(path, poses=poses.data, fps=poses.fps)
    else:
        raise UnsupportedFormatError(suffix, supported_formats=[".npy", ".npz"])


# ============================================================================
# Built-in format handlers
# ============================================================================


@register_format(
    "wilor",
    description="WiLoR MANO hand model",
    num_keypoints=21,
    keypoint_type="hand",
)
class WiLoRFormat:
    """
    WiLoR H5 format (MANO hand model).

    H5 Structure:
        - frame_idx: (num_frames, 2) - sparse index [start_idx, count]
        - kpts_2d: (N, 21, 2) - 2D keypoints
        - kpts_3d: (N, 21, 3) - 3D keypoints
        - right: (N,) - handedness flag
        - mano/global_orient: (N, 1, 3, 3) - rotation matrices
        - mano/hand_pose: (N, 15, 3, 3) - joint rotations
        - mano/betas: (N, 10) - shape parameters
    """

    @staticmethod
    def load(
        path: Path,
        fps: float,
        keypoints: str = "3d",
        hand: str = "both",
        **kwargs,
    ) -> PoseSequence:
        """
        Load WiLoR poses from H5 file.

        Args:
            path: Path to H5 file
            fps: Frames per second
            keypoints: '2d' or '3d'
            hand: 'left', 'right', or 'both'
        """
        # Read through the unified detection reader, which handles BOTH the
        # canonical dense schema and every legacy WiLoR layout (the flat
        # ``img_idx`` files as well as the sparse ``frame_idx`` ones) — fixing
        # the historical round-trip mismatch where this loader assumed
        # ``frame_idx`` but the extractor wrote ``img_idx``.
        from sltk.io.detections import load_detections

        det = load_detections(path)
        kpts = det.keypoints_2d if keypoints == "2d" else det.keypoints_3d
        if kpts is None:
            raise FeatureNotFoundError(f"kpts_{keypoints}")
        T, D, num_keypoints, num_coords = kpts.shape
        right_flags = det.handedness  # (T, D): 1=right, 0=left, -1=unknown

        metadata = {"source_path": str(path), "num_detections": int(det.valid.sum())}
        for attr in ("video_name", "resolution"):
            if det.attrs.get(attr) is not None:
                metadata[attr] = det.attrs[attr]

        if hand == "both":
            # (T, 42, C): right hand in cols 0..20, left hand in cols 21..41.
            if right_flags is None:
                # Without handedness we cannot assign left vs right slots; fail
                # loudly rather than corrupt the (T, 42) output.
                raise FormatError(
                    "WiLoR hand='both' requires a 'right'/handedness dataset to "
                    "separate left/right hands; none found in H5. Load a single "
                    "hand ('left' or 'right') instead."
                )
            data = np.zeros((T, num_keypoints * 2, num_coords), dtype=np.float32)
            # Per-hand validity: col 0 = right present, col 1 = left present.
            # Annotated as a plain ndarray because the single-hand branch below
            # reassigns a 1-D (T,) confidence; without this mypy locks the type
            # to the 2-D shape inferred here.
            confidence: np.ndarray = np.zeros((T, 2), dtype=np.float32)
            for t in range(T):
                got_right = got_left = False
                for d in range(D):
                    if not det.valid[t, d]:
                        continue
                    if right_flags[t, d] == 1 and not got_right:
                        data[t, :num_keypoints] = kpts[t, d]
                        confidence[t, 0] = 1.0
                        got_right = True
                    elif right_flags[t, d] == 0 and not got_left:
                        data[t, num_keypoints:] = kpts[t, d]
                        confidence[t, 1] = 1.0
                        got_left = True
        else:
            want_right = hand == "right"
            data = np.zeros((T, num_keypoints, num_coords), dtype=np.float32)
            confidence = np.zeros(T, dtype=np.float32)
            for t in range(T):
                for d in range(D):
                    if not det.valid[t, d]:
                        continue
                    if right_flags is None or (int(right_flags[t, d]) == 1) == want_right:
                        data[t] = kpts[t, d]
                        confidence[t] = 1.0
                        break

        return PoseSequence(
            data=data,
            fps=fps,
            format="wilor",
            confidence=confidence,
            metadata=metadata,
        )


@register_format(
    "smplx",
    description="SMPL-X full body model",
    num_keypoints=55,
    keypoint_type="body",
)
class SMPLXFormat:
    """
    SMPL-X/NLF H5 format (full body model).

    H5 Structure:
        - frame_idx: (num_frames, 2) - sparse index
        - joints2d: (N, 55, 2) - 2D joints
        - joints3d: (N, 55, 3) - 3D joints
        - smplx/global_orient: (N, 3) - axis-angle
        - smplx/body_pose: (N, 63) - axis-angle (21 joints × 3)
        - smplx/betas: (N, 10) - shape parameters
    """

    @staticmethod
    def load(
        path: Path,
        fps: float,
        keypoints: str = "3d",
        **kwargs,
    ) -> PoseSequence:
        """
        Load SMPL-X poses from H5 file.

        Args:
            path: Path to H5 file
            fps: Frames per second
            keypoints: '2d' or '3d'
        """
        # Read through the unified detection reader (handles the canonical dense
        # schema AND legacy NLF files keyed by img_idx or frame_idx), then take
        # the first valid detection (one person) per frame.
        from sltk.io.detections import load_detections

        det = load_detections(path)
        joints = det.keypoints_2d if keypoints == "2d" else det.keypoints_3d
        if joints is None:
            raise FeatureNotFoundError(f"joints{keypoints}")
        T, D, num_keypoints, num_coords = joints.shape

        data = np.zeros((T, num_keypoints, num_coords), dtype=np.float32)
        confidence = np.zeros((T, num_keypoints), dtype=np.float32)
        # keypoint_scores carries 1/(1+uncertainty) for NLF; fall back to 1.0.
        ks = det.keypoint_scores
        for t in range(T):
            for d in range(D):
                if not det.valid[t, d]:
                    continue
                data[t] = joints[t, d]
                confidence[t] = ks[t, d] if ks is not None else 1.0
                break

        metadata = {"source_path": str(path), "num_detections": int(det.valid.sum())}
        for attr in ("video_name", "resolution", "fov"):
            if det.attrs.get(attr) is not None:
                metadata[attr] = det.attrs[attr]

        return PoseSequence(
            data=data,
            fps=fps,
            format="smplx",
            confidence=confidence,
            metadata=metadata,
        )


@register_format(
    "mediapipe",
    description="MediaPipe Holistic",
    num_keypoints=543,
    keypoint_type="holistic",
)
class MediaPipeFormat:
    """MediaPipe Holistic format (33 pose + 21×2 hands + 468 face)."""

    @staticmethod
    def load(path: Path, fps: float, **kwargs) -> PoseSequence:
        """Load MediaPipe poses from numpy file."""
        data = np.load(path)

        # MediaPipe might be saved in various shapes
        if data.ndim == 2:
            # Try to infer structure
            if data.shape[1] == 543 * 4:
                data = data.reshape(-1, 543, 4)
            elif data.shape[1] == 543 * 3:
                data = data.reshape(-1, 543, 3)

        return PoseSequence(
            data=data,
            fps=fps,
            format="mediapipe",
            metadata={"source_path": str(path)},
        )
