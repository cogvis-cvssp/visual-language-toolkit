"""
Pose processing and normalization utilities.
"""

from vltk.processing.normalization import (
    normalize_poses,
    shoulder_center,
    hip_center,
    face_center,
    wrist_center,
    scale_to_unit_torso,
    scale_to_unit_shoulders,
    scale_to_unit_palm,
    align_facing_direction,
    compute_velocity,
    compute_acceleration,
)

__all__ = [
    "normalize_poses",
    "shoulder_center",
    "hip_center",
    "face_center",
    "wrist_center",
    "scale_to_unit_torso",
    "scale_to_unit_shoulders",
    "scale_to_unit_palm",
    "align_facing_direction",
    "compute_velocity",
    "compute_acceleration",
]
