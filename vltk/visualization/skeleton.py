"""Pure skeleton drawing functions using OpenCV.

All functions draw directly onto a BGR frame (numpy array) in-place.
Colors are in BGR format for OpenCV.
"""

from __future__ import annotations

import numpy as np

_INT32_MAX = 2**31 - 1
_INT32_MIN = -(2**31)

# ============================================================================
# Connection Constants
# ============================================================================

# MediaPipe Pose 33-landmark body connections
MEDIAPIPE_BODY_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),    # Right eye
    (0, 4), (4, 5), (5, 6), (6, 8),    # Left eye
    (9, 10),                             # Mouth
    (11, 12),                            # Shoulders
    (11, 13), (13, 15),                  # Left arm
    (12, 14), (14, 16),                  # Right arm
    (15, 17), (15, 19), (15, 21), (17, 19),  # Left wrist
    (16, 18), (16, 20), (16, 22), (18, 20),  # Right wrist
    (11, 23), (12, 24), (23, 24),        # Torso
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),  # Left leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),  # Right leg
]

# 21-joint hand connections (shared by MediaPipe hands and WiLoR)
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]

# SMPL-X 55-joint body connections (22 body + 15 left hand + 15 right hand + 3 jaw/eyes)
# Reduced to the primary skeleton topology
SMPLX_BODY_CONNECTIONS: list[tuple[int, int]] = [
    # Spine
    (0, 1), (1, 2), (2, 3), (3, 6), (6, 9), (9, 12), (12, 15),
    # Left arm
    (9, 13), (13, 16), (16, 18), (18, 20),
    # Right arm
    (9, 14), (14, 17), (17, 19), (19, 21),
    # Left leg
    (0, 1), (1, 4), (4, 7), (7, 10),
    # Right leg
    (0, 2), (2, 5), (5, 8), (8, 11),
]

# SMPL-X hand joints start at index 25 (left) and 40 (right), 15 joints each
SMPLX_HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2),     # Thumb
    (0, 3), (3, 4),     # Index
    (0, 5), (5, 6),     # Middle (6->7 not in 15-joint)
    (0, 7), (7, 8),     # Ring
    (0, 9), (9, 10),    # Pinky
    (0, 11), (11, 12),  # Extra
    (0, 13), (13, 14),  # Extra
]

# ============================================================================
# Color Scheme (BGR for OpenCV)
# ============================================================================

COLOR_BODY = (250, 165, 96)       # Blue-ish (matches PoseViewer2D #60a5fa)
COLOR_LEFT_HAND = (74, 222, 128)  # Green (matches #4ade80)
COLOR_RIGHT_HAND = (168, 85, 247)  # Purple (matches #f755a8 -> BGR)
COLOR_JOINT = (255, 255, 255)     # White joint dots


def _line_thickness(h: int, w: int) -> int:
    """Scale line thickness with frame resolution."""
    return max(1, int(min(h, w) / 300))


def _circle_radius(h: int, w: int) -> int:
    """Scale joint circle radius with frame resolution."""
    return max(1, int(min(h, w) / 200))


def _draw_connections(
    frame: np.ndarray,
    keypoints: np.ndarray,
    connections: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.1,
) -> None:
    """Draw skeleton connections on a frame."""
    import cv2

    n_kpts = len(keypoints)
    for i, j in connections:
        if i >= n_kpts or j >= n_kpts:
            continue

        # Skip non-finite coordinates (NaN, Inf)
        if not (np.isfinite(keypoints[i][0]) and np.isfinite(keypoints[i][1])):
            continue
        if not (np.isfinite(keypoints[j][0]) and np.isfinite(keypoints[j][1])):
            continue

        # Clamp to int32 range for OpenCV compatibility
        x1 = max(_INT32_MIN, min(_INT32_MAX, int(keypoints[i][0])))
        y1 = max(_INT32_MIN, min(_INT32_MAX, int(keypoints[i][1])))
        x2 = max(_INT32_MIN, min(_INT32_MAX, int(keypoints[j][0])))
        y2 = max(_INT32_MIN, min(_INT32_MAX, int(keypoints[j][1])))

        # Skip zero-coordinate points (no detection)
        if (x1 == 0 and y1 == 0) or (x2 == 0 and y2 == 0):
            continue

        # Skip low-confidence joints
        if confidence is not None:
            if i < len(confidence) and confidence[i] < min_confidence:
                continue
            if j < len(confidence) and confidence[j] < min_confidence:
                continue

        cv2.line(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)


def _draw_joints(
    frame: np.ndarray,
    keypoints: np.ndarray,
    radius: int,
    color: tuple[int, int, int] = COLOR_JOINT,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.1,
) -> None:
    """Draw joint circles on a frame."""
    import cv2

    for idx, kpt in enumerate(keypoints):
        if not (np.isfinite(kpt[0]) and np.isfinite(kpt[1])):
            continue
        x = max(_INT32_MIN, min(_INT32_MAX, int(kpt[0])))
        y = max(_INT32_MIN, min(_INT32_MAX, int(kpt[1])))
        if x == 0 and y == 0:
            continue
        if confidence is not None and idx < len(confidence) and confidence[idx] < min_confidence:
            continue
        cv2.circle(frame, (x, y), radius, color, -1, cv2.LINE_AA)


# ============================================================================
# Public Drawing Functions
# ============================================================================


def draw_mediapipe_skeleton(
    frame: np.ndarray,
    keypoints: np.ndarray,
    confidence: np.ndarray | None = None,
    hands_l: np.ndarray | None = None,
    hands_r: np.ndarray | None = None,
) -> None:
    """Draw MediaPipe skeleton on a video frame.

    Args:
        frame: BGR video frame (H, W, 3), modified in-place.
        keypoints: Body landmarks shape (33, 2|3). If values < 2, treated as
            normalized 0-1 and scaled to frame dimensions.
        confidence: Per-joint confidence (33,). Joints below 0.1 are hidden.
        hands_l: Left hand landmarks (21, 2|3). Same normalization rules.
        hands_r: Right hand landmarks (21, 2|3). Same normalization rules.
    """
    h, w = frame.shape[:2]
    thickness = _line_thickness(h, w)
    radius = _circle_radius(h, w)

    def to_pixels(kpts: np.ndarray) -> np.ndarray:
        """Convert normalized coords to pixel coords if needed."""
        kpts = np.asarray(kpts, dtype=np.float64)
        result = kpts[:, :2].copy()
        # Use nanmax to handle NaN values; check if all finite values are in [0, 1]
        finite_mask = np.isfinite(result)
        if finite_mask.any():
            max_val = np.nanmax(np.abs(result[finite_mask]))
            if max_val <= 1.0:
                result[:, 0] *= w
                result[:, 1] *= h
        return result

    body_px = to_pixels(keypoints)

    # Draw body
    _draw_connections(frame, body_px, MEDIAPIPE_BODY_CONNECTIONS, COLOR_BODY, thickness, confidence)
    _draw_joints(frame, body_px, radius, COLOR_BODY, confidence)

    # Draw left hand
    if hands_l is not None and len(hands_l) > 0:
        lh_px = to_pixels(hands_l)
        _draw_connections(frame, lh_px, HAND_CONNECTIONS, COLOR_LEFT_HAND, thickness)
        _draw_joints(frame, lh_px, radius, COLOR_LEFT_HAND)

    # Draw right hand
    if hands_r is not None and len(hands_r) > 0:
        rh_px = to_pixels(hands_r)
        _draw_connections(frame, rh_px, HAND_CONNECTIONS, COLOR_RIGHT_HAND, thickness)
        _draw_joints(frame, rh_px, radius, COLOR_RIGHT_HAND)


def draw_wilor_hands(
    frame: np.ndarray,
    kpts_2d: np.ndarray,
    right_flags: np.ndarray | None = None,
) -> None:
    """Draw WiLoR hand detections on a video frame.

    Args:
        frame: BGR video frame (H, W, 3), modified in-place.
        kpts_2d: 2D keypoints shape (N, 21, 2) in pixel coords.
        right_flags: Boolean array (N,) -- True means right hand.
            If None, alternates left/right.
    """
    h, w = frame.shape[:2]
    thickness = _line_thickness(h, w)
    radius = _circle_radius(h, w)

    for det_idx in range(len(kpts_2d)):
        hand_kpts = kpts_2d[det_idx]  # (21, 2)
        is_right = right_flags[det_idx] if right_flags is not None else (det_idx % 2 == 1)
        color = COLOR_RIGHT_HAND if is_right else COLOR_LEFT_HAND

        _draw_connections(frame, hand_kpts, HAND_CONNECTIONS, color, thickness)
        _draw_joints(frame, hand_kpts, radius, color)


def draw_nlf_body(
    frame: np.ndarray,
    joints2d: np.ndarray,
) -> None:
    """Draw NLF/SMPL-X body skeleton on a video frame.

    Args:
        frame: BGR video frame (H, W, 3), modified in-place.
        joints2d: 2D joint positions shape (N, 55, 2) in pixel coords.
            For each detection: 22 body + 15 left hand + 15 right hand + 3 extra.
    """
    h, w = frame.shape[:2]
    thickness = _line_thickness(h, w)
    radius = _circle_radius(h, w)

    for det_idx in range(len(joints2d)):
        joints = joints2d[det_idx]  # (55, 2)

        # Body joints (0-21)
        body_joints = joints[:22]
        _draw_connections(frame, body_joints, SMPLX_BODY_CONNECTIONS, COLOR_BODY, thickness)
        _draw_joints(frame, body_joints, radius, COLOR_BODY)

        # Left hand (22-36, mapped to 0-14 for SMPLX_HAND_CONNECTIONS)
        left_hand = joints[22:37]
        if len(left_hand) == 15:
            _draw_connections(frame, left_hand, SMPLX_HAND_CONNECTIONS, COLOR_LEFT_HAND, thickness)
            _draw_joints(frame, left_hand, radius, COLOR_LEFT_HAND)

        # Right hand (37-51, mapped to 0-14)
        right_hand = joints[37:52]
        if len(right_hand) == 15:
            _draw_connections(
                frame, right_hand, SMPLX_HAND_CONNECTIONS, COLOR_RIGHT_HAND, thickness
            )
            _draw_joints(frame, right_hand, radius, COLOR_RIGHT_HAND)

        # Extra joints (52-54: jaw/eyes) -- draw as dots only
        extra_joints = joints[52:55]
        if len(extra_joints) > 0:
            _draw_joints(frame, extra_joints, radius, COLOR_BODY)
