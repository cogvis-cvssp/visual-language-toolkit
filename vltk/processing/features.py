"""
Feature extraction for sign language segmentation.

Computes:
- Angle features (104 dims): body (22) + right hand (41) + left hand (41)
- HaMeR features (288 dims): MANO hand pose rotation matrices flattened

These features were used by the legacy segmenter. The v2 segmenter uses WiLoR H5 features directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def compute_angle_features(
    body_poses: np.ndarray,
    right_hand_poses: np.ndarray,
    left_hand_poses: np.ndarray,
    mano_right: dict[str, np.ndarray] | None = None,
    mano_left: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """
    Compute angle features for segmentation (104 dimensions).

    Args:
        body_poses: MediaPipe body keypoints (T, 33, 3)
        right_hand_poses: Right hand keypoints (T, 21, 3)
        left_hand_poses: Left hand keypoints (T, 21, 3)
        mano_right: Optional MANO params for right hand with 'hand_pose' key
        mano_left: Optional MANO params for left hand with 'hand_pose' key

    Returns:
        Angle features array (T, 104)
    """
    # Body angles (22 dims) - computed from body pose joint angles
    body_angles = compute_body_angles(body_poses)  # (T, 22)

    # Hand angles (41 dims each) - from MANO or computed from keypoints
    if mano_right is not None and "hand_pose" in mano_right:
        right_angles = mano_to_euler_angles(mano_right["hand_pose"])
    else:
        right_angles = compute_hand_angles(right_hand_poses)

    if mano_left is not None and "hand_pose" in mano_left:
        left_angles = mano_to_euler_angles(mano_left["hand_pose"])
    else:
        left_angles = compute_hand_angles(left_hand_poses)

    # Ensure all have same length
    min_len = min(len(body_angles), len(right_angles), len(left_angles))
    body_angles = body_angles[:min_len]
    right_angles = right_angles[:min_len]
    left_angles = left_angles[:min_len]

    # Concatenate: body (22) + right (41) + left (41) = 104
    angle_features = np.concatenate([body_angles, right_angles, left_angles], axis=-1)

    return angle_features.astype(np.float32)


def compute_body_angles(body_poses: np.ndarray) -> np.ndarray:
    """
    Compute body joint angles from MediaPipe body keypoints.

    Computes relative angles between connected body joints.

    Args:
        body_poses: MediaPipe body keypoints (T, 33, 3)

    Returns:
        Body angle features (T, 22)
    """
    T = len(body_poses)

    # MediaPipe body joint connections for angle computation
    # Format: (parent, joint, child) - compute angle at joint
    body_joints = [
        # Torso/spine
        (11, 23, 25),  # left hip angle
        (12, 24, 26),  # right hip angle
        (23, 11, 13),  # left shoulder angle
        (24, 12, 14),  # right shoulder angle
        # Arms
        (11, 13, 15),  # left elbow
        (12, 14, 16),  # right elbow
        (13, 15, 17),  # left wrist
        (14, 16, 18),  # right wrist
        # Legs (optional but helps with body orientation)
        (23, 25, 27),  # left knee
        (24, 26, 28),  # right knee
        (25, 27, 29),  # left ankle
        (26, 28, 30),  # right ankle
    ]

    angles = np.zeros((T, 22), dtype=np.float32)

    for i, (parent, joint, child) in enumerate(body_joints):
        if (
            parent < body_poses.shape[1]
            and joint < body_poses.shape[1]
            and child < body_poses.shape[1]
        ):
            v1 = body_poses[:, parent, :] - body_poses[:, joint, :]
            v2 = body_poses[:, child, :] - body_poses[:, joint, :]

            # Compute angle between vectors
            cos_angle = np.sum(v1 * v2, axis=-1) / (
                np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8
            )
            cos_angle = np.clip(cos_angle, -1, 1)
            angles[:, i] = np.arccos(cos_angle)

    # Fill remaining dims with velocity/orientation features
    # Shoulder orientation (roll, pitch, yaw approximations)
    left_shoulder = body_poses[:, 11, :]
    right_shoulder = body_poses[:, 12, :]
    shoulder_vec = right_shoulder - left_shoulder

    # Normalize and use components as features
    shoulder_norm = np.linalg.norm(shoulder_vec, axis=-1, keepdims=True) + 1e-8
    shoulder_unit = shoulder_vec / shoulder_norm
    angles[:, 12:15] = shoulder_unit  # 3 dims

    # Hip orientation
    left_hip = body_poses[:, 23, :]
    right_hip = body_poses[:, 24, :]
    hip_vec = right_hip - left_hip
    hip_norm = np.linalg.norm(hip_vec, axis=-1, keepdims=True) + 1e-8
    hip_unit = hip_vec / hip_norm
    angles[:, 15:18] = hip_unit  # 3 dims

    # Wrist positions relative to shoulders (normalized)
    left_wrist = body_poses[:, 15, :]
    right_wrist = body_poses[:, 16, :]
    angles[:, 18:20] = (left_wrist[:, :2] - left_shoulder[:, :2]) / shoulder_norm  # 2 dims
    angles[:, 20:22] = (right_wrist[:, :2] - right_shoulder[:, :2]) / shoulder_norm  # 2 dims

    return angles


def compute_hand_angles(hand_poses: np.ndarray) -> np.ndarray:
    """
    Compute hand joint angles from 21 keypoints.

    Args:
        hand_poses: Hand keypoints (T, 21, 3)

    Returns:
        Hand angle features (T, 41)
    """
    T = len(hand_poses)
    angles = np.zeros((T, 41), dtype=np.float32)

    # Hand joint connections (21 keypoints, ~20 bones)
    # Each finger: MCP, PIP, DIP, TIP
    finger_bases = [1, 5, 9, 13, 17]  # MCP joints

    idx = 0
    for finger_idx, base in enumerate(finger_bases):
        # Finger joints: base, base+1, base+2, base+3
        joints = (
            [0, base, base + 1, base + 2, base + 3]
            if finger_idx == 0
            else [base, base + 1, base + 2, base + 3]
        )

        for i in range(len(joints) - 2):
            if idx >= 41:
                break
            parent, joint, child = joints[i], joints[i + 1], joints[i + 2]

            v1 = hand_poses[:, parent, :] - hand_poses[:, joint, :]
            v2 = hand_poses[:, child, :] - hand_poses[:, joint, :]

            # Angle between vectors
            cos_angle = np.sum(v1 * v2, axis=-1) / (
                np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8
            )
            cos_angle = np.clip(cos_angle, -1, 1)
            angles[:, idx] = np.arccos(cos_angle)
            idx += 1

            # Also compute rotation components (spread across 3 dims per joint)
            if idx + 2 < 41:
                cross = np.cross(v1, v2)
                cross_norm = np.linalg.norm(cross, axis=-1, keepdims=True) + 1e-8
                angles[:, idx : idx + 3] = cross / cross_norm
                idx += 3

    # Wrist rotation relative to palm (global orientation)
    wrist = hand_poses[:, 0, :]
    middle_mcp = hand_poses[:, 9, :]
    palm_vec = middle_mcp - wrist
    palm_norm = np.linalg.norm(palm_vec, axis=-1, keepdims=True) + 1e-8

    remaining = 41 - idx
    if remaining > 0:
        angles[:, idx : idx + min(3, remaining)] = (palm_vec / palm_norm)[:, : min(3, remaining)]

    return angles


def mano_to_euler_angles(hand_pose: np.ndarray) -> np.ndarray:
    """
    Convert MANO hand pose rotation matrices to Euler angles.

    Args:
        hand_pose: MANO hand pose rotations (T, 15, 3, 3) or (N, 15, 3, 3)

    Returns:
        Euler angles (T, 41) - 15 joints × ~3 angles each ≈ 41
    """
    if hand_pose.ndim == 3:
        hand_pose = hand_pose[np.newaxis, ...]

    T = hand_pose.shape[0]
    angles = np.zeros((T, 41), dtype=np.float32)

    # Convert each rotation matrix to Euler angles (ZYX convention)
    for t in range(T):
        idx = 0
        for j in range(min(15, hand_pose.shape[1])):
            if idx + 3 > 41:
                break
            R = hand_pose[t, j]

            # Extract Euler angles from rotation matrix
            sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
            singular = sy < 1e-6

            if not singular:
                x = np.arctan2(R[2, 1], R[2, 2])
                y = np.arctan2(-R[2, 0], sy)
                z = np.arctan2(R[1, 0], R[0, 0])
            else:
                x = np.arctan2(-R[1, 2], R[1, 1])
                y = np.arctan2(-R[2, 0], sy)
                z = 0

            # Store angles (clamped for numerical stability)
            if idx < 41:
                angles[t, idx] = np.clip(x, -np.pi, np.pi)
                idx += 1
            if idx < 41:
                angles[t, idx] = np.clip(y, -np.pi, np.pi)
                idx += 1
            if idx < 41:
                angles[t, idx] = np.clip(z, -np.pi, np.pi)
                idx += 1

    return angles


def compute_hamer_features(
    mano_global_orient_right: np.ndarray,
    mano_hand_pose_right: np.ndarray,
    mano_global_orient_left: np.ndarray,
    mano_hand_pose_left: np.ndarray,
) -> np.ndarray:
    """
    Compute HaMeR features from MANO parameters (288 dimensions).

    HaMeR features are flattened rotation matrices:
    - 2 hands × 15 joints × 3×3 rotation = 270
    - 2 hands × 1 global × 3×3 rotation = 18
    - Total: 288

    Args:
        mano_global_orient_right: Right hand global orientation (T, 1, 3, 3)
        mano_hand_pose_right: Right hand joint rotations (T, 15, 3, 3)
        mano_global_orient_left: Left hand global orientation (T, 1, 3, 3)
        mano_hand_pose_left: Left hand joint rotations (T, 15, 3, 3)

    Returns:
        HaMeR features (T, 288)
    """
    T = mano_hand_pose_right.shape[0]

    # Flatten rotation matrices
    # hand_pose: (T, 15, 3, 3) -> (T, 135)
    # global_orient: (T, 1, 3, 3) -> (T, 9)

    hand_pose_right_flat = mano_hand_pose_right.reshape(T, -1)  # (T, 135)
    hand_pose_left_flat = mano_hand_pose_left.reshape(T, -1)  # (T, 135)
    global_orient_right_flat = mano_global_orient_right.reshape(T, -1)  # (T, 9)
    global_orient_left_flat = mano_global_orient_left.reshape(T, -1)  # (T, 9)

    # Concatenate: [right_hand_pose, left_hand_pose, right_global, left_global]
    # = 135 + 135 + 9 + 9 = 288
    hamer_features = np.concatenate(
        [
            hand_pose_right_flat,
            hand_pose_left_flat,
            global_orient_right_flat,
            global_orient_left_flat,
        ],
        axis=-1,
    )

    return hamer_features.astype(np.float32)


def load_features_from_h5(
    mediapipe_path: str | Path,
    wilor_path: str | Path,
    num_frames: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load and compute features from MediaPipe and WiLoR H5 files.

    Args:
        mediapipe_path: Path to MediaPipe H5 file
        wilor_path: Path to WiLoR H5 file
        num_frames: Expected number of frames (for alignment)

    Returns:
        Tuple of (angle_features, hamer_features)
    """
    import h5py

    try:
        import hdf5plugin  # noqa: F401 — registers LZ4/BLOSC HDF5 filters
    except ImportError:
        pass  # Optional: only needed for compressed H5 files (e.g. from WiLoR Docker)

    mediapipe_path = Path(mediapipe_path)
    wilor_path = Path(wilor_path)

    # Load MediaPipe body poses
    with h5py.File(mediapipe_path, "r") as f:
        if "poses" in f:
            body_poses = f["poses"][:]
        elif "body" in f:
            body_poses = f["body"][:]
        else:
            # Try to find body poses in common locations
            body_poses = None
            for key in ["body_poses", "pose_landmarks", "landmarks"]:
                if key in f:
                    body_poses = f[key][:]
                    break
            if body_poses is None:
                raise ValueError(f"Could not find body poses in {mediapipe_path}")

        # Get hand poses if available
        left_hand = f["left_hand"][:] if "left_hand" in f else np.zeros((len(body_poses), 21, 3))
        right_hand = f["right_hand"][:] if "right_hand" in f else np.zeros((len(body_poses), 21, 3))

    # Load WiLoR MANO parameters
    with h5py.File(wilor_path, "r") as f:
        # Support both formats:
        #   frame_idx: shape (num_frames, 2), each entry is (start_idx, count)
        #   img_idx: shape (num_detections,), each entry is the frame number
        frame_idx = f["frame_idx"][:] if "frame_idx" in f else None
        img_idx = f["img_idx"][:] if "img_idx" in f else None

        # Get number of video frames
        if num_frames is None:
            if frame_idx is not None:
                num_frames = len(frame_idx)
            elif img_idx is not None:
                num_frames = int(img_idx.max()) + 1
            else:
                num_frames = len(body_poses)

        # Initialize arrays for per-frame MANO params
        mano_hand_pose_right = np.zeros((num_frames, 15, 3, 3), dtype=np.float32)
        mano_hand_pose_left = np.zeros((num_frames, 15, 3, 3), dtype=np.float32)
        mano_global_orient_right = np.eye(3, dtype=np.float32)[np.newaxis, np.newaxis, ...].repeat(
            num_frames, axis=0
        )
        mano_global_orient_left = np.eye(3, dtype=np.float32)[np.newaxis, np.newaxis, ...].repeat(
            num_frames, axis=0
        )

        # Load MANO parameters
        if "mano" in f:
            mano_group = f["mano"]
            hand_pose_data = (
                mano_group["hand_pose"][:].astype(np.float32)
                if "hand_pose" in mano_group
                else None
            )
            global_orient_data = (
                mano_group["global_orient"][:].astype(np.float32)
                if "global_orient" in mano_group
                else None
            )

            # Get handedness
            right_mask = f["right"][:] if "right" in f else np.ones(len(hand_pose_data), dtype=bool)

            def _assign_detection(det_idx):
                """Assign a single detection to the appropriate hand array."""
                is_right = right_mask[det_idx] if det_idx < len(right_mask) else True
                if is_right:
                    mano_hand_pose_right[frame] = hand_pose_data[det_idx]
                    if global_orient_data is not None:
                        mano_global_orient_right[frame] = global_orient_data[det_idx]
                else:
                    mano_hand_pose_left[frame] = hand_pose_data[det_idx]
                    if global_orient_data is not None:
                        mano_global_orient_left[frame] = global_orient_data[det_idx]

            if hand_pose_data is not None:
                if frame_idx is not None:
                    # Legacy format: frame_idx[frame] = (start_idx, count)
                    for frame in range(num_frames):
                        if frame < len(frame_idx):
                            start_idx, count = frame_idx[frame]
                            if start_idx >= 0 and count > 0:
                                for i in range(min(count, 2)):
                                    det_idx = int(start_idx + i)
                                    if det_idx < len(hand_pose_data):
                                        _assign_detection(det_idx)
                elif img_idx is not None:
                    # WiLoR format: img_idx[det] = frame_number
                    for det_idx in range(len(img_idx)):
                        frame = int(img_idx[det_idx])
                        if frame < num_frames and det_idx < len(hand_pose_data):
                            _assign_detection(det_idx)

    # Compute angle features
    angle_features = compute_angle_features(
        body_poses=body_poses[:num_frames],
        right_hand_poses=right_hand[:num_frames],
        left_hand_poses=left_hand[:num_frames],
    )

    # Compute HaMeR features
    hamer_features = compute_hamer_features(
        mano_global_orient_right=mano_global_orient_right,
        mano_hand_pose_right=mano_hand_pose_right,
        mano_global_orient_left=mano_global_orient_left,
        mano_hand_pose_left=mano_hand_pose_left,
    )

    return angle_features, hamer_features


def save_features(
    angle_features: np.ndarray,
    hamer_features: np.ndarray,
    angles_path: str | Path,
    hamer_path: str | Path,
) -> tuple[Path, Path]:
    """
    Save computed features to files.

    Args:
        angle_features: Angle features (T, 104)
        hamer_features: HaMeR features (T, 288)
        angles_path: Output path for angle features (.pt or .npy)
        hamer_path: Output path for HaMeR features (.lzma or .npy)

    Returns:
        Tuple of (angles_path, hamer_path)
    """
    import lzma
    import pickle

    import torch

    angles_path = Path(angles_path)
    hamer_path = Path(hamer_path)

    # Ensure directories exist
    angles_path.parent.mkdir(parents=True, exist_ok=True)
    hamer_path.parent.mkdir(parents=True, exist_ok=True)

    # Save angle features
    if angles_path.suffix == ".pt":
        torch.save(
            {
                "body_angles": angle_features[:, :22],
                "right_angles": angle_features[:, 22:63],
                "left_angles": angle_features[:, 63:104],
            },
            angles_path,
        )
    else:
        np.save(angles_path, angle_features)

    # Save HaMeR features
    if hamer_path.suffix == ".lzma":
        with lzma.open(hamer_path, "wb") as f:
            pickle.dump({"features": hamer_features}, f)
    else:
        np.save(hamer_path, hamer_features)

    return angles_path, hamer_path
