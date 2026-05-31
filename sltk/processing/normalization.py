"""
Pose normalization methods for consistent coordinate systems.

Provides methods to normalize poses across different signers and recording setups,
enabling fair comparisons and better model generalization.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from sltk.data.core import PoseSequence

# Standard keypoint indices for different pose formats
KEYPOINT_INDICES = {
    "smplx": {
        "left_shoulder": 16,
        "right_shoulder": 17,
        "left_hip": 1,
        "right_hip": 2,
        "pelvis": 0,
        "neck": 12,
        # Canonical SMPL-X 55-joint order has no nose joint; 22=jaw, 23=left_eye,
        # 24=right_eye, and 25+ are hand joints (see compute_body_angles_from_smplx).
        # Previous "nose"=24/"left_ear"=25/"right_ear"=26 were a right-eye joint and
        # hand joints, biasing face_center laterally. Use the eye joints instead so
        # face_center falls back to the symmetric eye midpoint.
        "left_eye": 23,
        "right_eye": 24,
    },
    "mediapipe": {
        "left_shoulder": 11,
        "right_shoulder": 12,
        "left_hip": 23,
        "right_hip": 24,
        "nose": 0,
        "left_ear": 7,
        "right_ear": 8,
    },
    "wilor": {
        # WiLoR is hand-only, wrist is index 0
        "wrist": 0,
        "middle_mcp": 9,  # Middle finger base for palm center
    },
}


CenterMethod = Literal["shoulder_centered", "hip_centered", "face_centered", "wrist_centered"]
ScaleMethod = Literal["unit_torso", "unit_shoulders", "unit_palm", "none"]

# Number of leading channels that hold spatial coordinates (x, y[, z]). Any trailing
# channel (e.g. MediaPipe visibility/confidence) must not be scaled or recentered, since
# the scale/center are derived from spatial geometry and would corrupt those values.
_MAX_SPATIAL_DIMS = 3


def _spatial_dims(data: np.ndarray) -> int:
    """Number of spatial coordinate channels in ``data`` (caps at 3, e.g. XY or XYZ)."""
    return min(data.shape[-1], _MAX_SPATIAL_DIMS)


def normalize_poses(
    poses: PoseSequence,
    method: CenterMethod = "shoulder_centered",
    scale: ScaleMethod = "unit_torso",
    align_facing: bool = True,
    keypoint_indices: dict | None = None,
) -> PoseSequence:
    """
    Normalize poses to a consistent coordinate system.

    Args:
        poses: Input PoseSequence
        method: Centering method
            - "shoulder_centered": Center between shoulders
            - "hip_centered": Center at pelvis/hip midpoint
            - "face_centered": Center at nose/face
            - "wrist_centered": Center at wrist (for hand-only data)
        scale: Scaling method
            - "unit_torso": Scale so torso height = 1
            - "unit_shoulders": Scale so shoulder width = 1
            - "unit_palm": Scale so palm size = 1 (for hand data)
            - "none": No scaling
        align_facing: Whether to rotate poses to face forward (Z-axis)
        keypoint_indices: Optional custom keypoint index mapping

    Returns:
        Normalized PoseSequence

    Example:
        >>> normalized = normalize_poses(
        ...     poses,
        ...     method="shoulder_centered",
        ...     scale="unit_torso",
        ...     align_facing=True
        ... )
    """
    data = poses.data.copy()

    # Get keypoint indices for this format
    if keypoint_indices is None:
        keypoint_indices = KEYPOINT_INDICES.get(poses.format, {})

    # Apply centering
    if method == "shoulder_centered":
        data = shoulder_center(data, keypoint_indices)
    elif method == "hip_centered":
        data = hip_center(data, keypoint_indices)
    elif method == "face_centered":
        data = face_center(data, keypoint_indices)
    elif method == "wrist_centered":
        data = wrist_center(data, keypoint_indices)

    # Apply scaling
    if scale == "unit_torso":
        data = scale_to_unit_torso(data, keypoint_indices)
    elif scale == "unit_shoulders":
        data = scale_to_unit_shoulders(data, keypoint_indices)
    elif scale == "unit_palm":
        data = scale_to_unit_palm(data, keypoint_indices)

    # Apply rotation alignment
    if align_facing and data.shape[-1] >= 3:
        data = align_facing_direction(data, keypoint_indices)

    return PoseSequence(
        data=data,
        fps=poses.fps,
        format=poses.format,
        confidence=poses.confidence,
        metadata={**poses.metadata, "normalized": True, "norm_method": method, "norm_scale": scale},
    )


def shoulder_center(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """
    Center poses at the midpoint between shoulders.

    Args:
        data: Pose array (T, N, C)
        indices: Keypoint index mapping

    Returns:
        Centered pose array
    """
    left_idx = indices.get("left_shoulder")
    right_idx = indices.get("right_shoulder")

    # Only recenter spatial channels; leave any trailing confidence/visibility channel intact.
    s = _spatial_dims(data)
    sp = data[..., :s]
    if left_idx is None or right_idx is None:
        # Fallback: center at mean of all keypoints
        center = np.mean(sp, axis=1, keepdims=True)
    else:
        center = (sp[:, left_idx : left_idx + 1, :] + sp[:, right_idx : right_idx + 1, :]) / 2

    out = data.copy()
    out[..., :s] = sp - center
    return out


def hip_center(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Center poses at the hip/pelvis midpoint."""
    pelvis_idx = indices.get("pelvis")

    # Only recenter spatial channels; leave any trailing confidence/visibility channel intact.
    s = _spatial_dims(data)
    sp = data[..., :s]
    if pelvis_idx is not None:
        center = sp[:, pelvis_idx : pelvis_idx + 1, :]
    else:
        left_idx = indices.get("left_hip")
        right_idx = indices.get("right_hip")

        if left_idx is not None and right_idx is not None:
            center = (sp[:, left_idx : left_idx + 1, :] + sp[:, right_idx : right_idx + 1, :]) / 2
        else:
            center = np.mean(sp, axis=1, keepdims=True)

    out = data.copy()
    out[..., :s] = sp - center
    return out


def face_center(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Center poses at the nose/face position."""
    nose_idx = indices.get("nose")

    # Only recenter spatial channels; leave any trailing confidence/visibility channel intact.
    s = _spatial_dims(data)
    sp = data[..., :s]
    if nose_idx is not None:
        center = sp[:, nose_idx : nose_idx + 1, :]
    else:
        # Try ear midpoint as fallback (mediapipe), then eye midpoint (smplx).
        left_ear = indices.get("left_ear")
        right_ear = indices.get("right_ear")
        left_eye = indices.get("left_eye")
        right_eye = indices.get("right_eye")

        if left_ear is not None and right_ear is not None:
            center = (sp[:, left_ear : left_ear + 1, :] + sp[:, right_ear : right_ear + 1, :]) / 2
        elif left_eye is not None and right_eye is not None:
            # SMPL-X has no nose joint; use the symmetric eye midpoint as the face origin.
            center = (sp[:, left_eye : left_eye + 1, :] + sp[:, right_eye : right_eye + 1, :]) / 2
        else:
            center = np.mean(sp, axis=1, keepdims=True)

    out = data.copy()
    out[..., :s] = sp - center
    return out


def wrist_center(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Center poses at the wrist (for hand-only data)."""
    wrist_idx = indices.get("wrist", 0)
    # Only recenter spatial channels; leave any trailing confidence/visibility channel intact.
    s = _spatial_dims(data)
    sp = data[..., :s]
    center = sp[:, wrist_idx : wrist_idx + 1, :]
    out = data.copy()
    out[..., :s] = sp - center
    return out


def scale_to_unit_torso(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Scale poses so that torso height equals 1."""
    # Estimate torso height from shoulders to hips
    left_shoulder = indices.get("left_shoulder")
    left_hip = indices.get("left_hip")

    if left_shoulder is not None and left_hip is not None:
        # Derive the scale from spatial coords only, and apply it to spatial coords only,
        # so any trailing confidence/visibility channel is left untouched.
        s = _spatial_dims(data)
        shoulder_pos = data[:, left_shoulder, :s]
        hip_pos = data[:, left_hip, :s]
        torso_length = np.linalg.norm(shoulder_pos - hip_pos, axis=-1, keepdims=True)
        torso_length = np.maximum(torso_length, 1e-6)  # Avoid division by zero

        # Average torso length across frames for stability
        avg_torso = np.mean(torso_length)
        if avg_torso > 1e-6:
            data = data.copy()
            data[..., :s] = data[..., :s] / avg_torso

    return data


def scale_to_unit_shoulders(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Scale poses so that shoulder width equals 1."""
    left_idx = indices.get("left_shoulder")
    right_idx = indices.get("right_shoulder")

    if left_idx is not None and right_idx is not None:
        # Derive the scale from spatial coords only, and apply it to spatial coords only,
        # so any trailing confidence/visibility channel is left untouched.
        s = _spatial_dims(data)
        left_pos = data[:, left_idx, :s]
        right_pos = data[:, right_idx, :s]
        shoulder_width = np.linalg.norm(left_pos - right_pos, axis=-1, keepdims=True)

        avg_width = np.mean(shoulder_width)
        if avg_width > 1e-6:
            data = data.copy()
            data[..., :s] = data[..., :s] / avg_width

    return data


def scale_to_unit_palm(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """Scale hand poses so that palm size equals 1."""
    wrist_idx = indices.get("wrist", 0)
    middle_mcp = indices.get("middle_mcp", 9)

    # Derive the scale from spatial coords only, and apply it to spatial coords only,
    # so any trailing confidence/visibility channel is left untouched.
    s = _spatial_dims(data)
    wrist_pos = data[:, wrist_idx, :s]
    middle_pos = data[:, middle_mcp, :s]
    palm_size = np.linalg.norm(middle_pos - wrist_pos, axis=-1, keepdims=True)

    avg_palm = np.mean(palm_size)
    if avg_palm > 1e-6:
        data = data.copy()
        data[..., :s] = data[..., :s] / avg_palm

    return data


def align_facing_direction(
    data: np.ndarray,
    indices: dict,
) -> np.ndarray:
    """
    Rotate poses so the person faces the camera (positive Z direction).

    Uses shoulder orientation to determine facing direction.
    """
    left_idx = indices.get("left_shoulder")
    right_idx = indices.get("right_shoulder")

    if left_idx is None or right_idx is None or data.shape[-1] < 3:
        return data

    # Calculate average shoulder vector
    left_shoulder = np.mean(data[:, left_idx, :], axis=0)
    right_shoulder = np.mean(data[:, right_idx, :], axis=0)

    shoulder_vec = right_shoulder - left_shoulder
    shoulder_vec[2] = 0  # Project to XY plane

    # Calculate rotation angle to align with X-axis
    if np.linalg.norm(shoulder_vec[:2]) > 1e-6:
        angle = np.arctan2(shoulder_vec[1], shoulder_vec[0])

        # Create rotation matrix (around Z-axis)
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        rot_matrix = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])

        # Apply rotation to all frames and keypoints
        original_shape = data.shape
        data_flat = data.reshape(-1, 3)
        data_rotated = data_flat @ rot_matrix.T
        data = data_rotated.reshape(original_shape)

    return data


def _smooth_time(arr: np.ndarray, window: int) -> np.ndarray:
    """
    Edge-aware moving-average smoothing along the time axis (axis 0).

    Uses ``scipy.ndimage.uniform_filter1d`` with ``mode="nearest"`` so boundary
    samples are averaged against replicated edge values rather than zero-padded.
    The previous ``np.convolve(..., mode="same")`` divided edge samples by the
    full window despite fewer real taps overlapping, attenuating onset/offset
    kinematics toward zero -- exactly the transitions short sign clips care about.
    This also vectorizes across keypoints/coords instead of a nested Python loop.
    """
    from scipy.ndimage import uniform_filter1d

    return uniform_filter1d(arr, size=window, axis=0, mode="nearest")


def compute_velocity(poses: PoseSequence, smooth_window: int = 5) -> np.ndarray:
    """
    Compute velocity (first derivative) of pose sequence.

    Args:
        poses: Input PoseSequence
        smooth_window: Optional smoothing window size

    Returns:
        Velocity array of shape (T-1, N, C)
    """
    data = poses.data
    velocity = np.diff(data, axis=0) * poses.fps

    if smooth_window > 1:
        velocity = _smooth_time(velocity, smooth_window)

    return velocity


def compute_acceleration(poses: PoseSequence, smooth_window: int = 5) -> np.ndarray:
    """
    Compute acceleration (second derivative) of pose sequence.

    Args:
        poses: Input PoseSequence
        smooth_window: Optional smoothing window size

    Returns:
        Acceleration array of shape (T-2, N, C)
    """
    data = poses.data
    velocity = np.diff(data, axis=0) * poses.fps
    acceleration = np.diff(velocity, axis=0) * poses.fps

    if smooth_window > 1:
        acceleration = _smooth_time(acceleration, smooth_window)

    return acceleration
