"""The (T, 184) SMPL-FX feature layout scored by the sign production metrics (torch-free).

Rotations are axis-angle; see :data:`FEATURE_SLICES` and docs/tutorials/production_eval.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURE_SLICES: dict[str, slice] = {
    "body": slice(0, 30),  # SMPL-X body_pose joints 11..20 (neck, collars, head, shoulders, elbows, wrists)
    "lhand": slice(30, 75),
    "rhand": slice(75, 120),
    "jaw": slice(120, 123),
    "expression": slice(123, 173),  # FLAME expression coefficients (not a rotation)
    "eyelids": slice(173, 175),  # FLAME eyelid parameters (not a rotation)
    "spine": slice(175, 184),  # SMPL-X body_pose joints 2, 5, 8
}  # fmt: skip
NUM_FEATURES = 184
ROTATION_DIMS = np.r_[0:123, 175:184]  # the axis-angle dims: body, hands, jaw, spine
BODY_JOINTS = list(range(11, 21))
SPINE_JOINTS = [2, 5, 8]


def _euler_to_axis_angle(euler: np.ndarray) -> np.ndarray:
    """Intrinsic ZYX Euler angles of VLT fits (R = Rz Ry Rx), (..., 3) -> axis-angle (..., 3)."""
    from scipy.spatial.transform import Rotation

    rotvec = Rotation.from_euler("ZYX", euler.reshape(-1, 3).astype(np.float64)).as_rotvec()
    return rotvec.reshape(euler.shape)


def smplfx_params_to_features(params: dict[str, np.ndarray]) -> np.ndarray:
    """VLT fit parameters (``params/smplx``, one person, Euler ZYX) -> (T, 184) float32, no root or shape."""
    num_frames = len(params["body_pose"])
    body = _euler_to_axis_angle(params["body_pose"].reshape(num_frames, 21, 3))  # (T, 21, 3)
    parts = [
        body[:, BODY_JOINTS].reshape(num_frames, 30),
        _euler_to_axis_angle(params["left_hand_pose"].reshape(num_frames, 15, 3)).reshape(-1, 45),
        _euler_to_axis_angle(params["right_hand_pose"].reshape(num_frames, 15, 3)).reshape(-1, 45),
        _euler_to_axis_angle(params["jaw_pose"].reshape(num_frames, 3)),
        params["expression"][:, :50],
        params.get("eyelid_params", np.zeros((num_frames, 2))),
        body[:, SPINE_JOINTS].reshape(num_frames, 9),
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def load_smplfx_features(path: str | Path, person: int = 0) -> tuple[np.ndarray, float]:
    """((T, 184) features, fps) of a VLT SMPL-FX fit H5; frames marked invalid are kept (interpolated)."""
    import h5py

    with h5py.File(path, "r") as f:
        params = {key: data[:, person] for key, data in f["params/smplx"].items()}
        fps = float(f.attrs["fps"])
    return smplfx_params_to_features(params), fps
