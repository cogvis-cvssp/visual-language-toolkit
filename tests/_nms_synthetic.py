"""Synthetic TEASER / NLF H5 writers for the NMS tests (no models, no GPU).

The real ``M28n_clip*.h5`` fixtures are not committed, so the NMS integration
tests used to skip everywhere. These writers produce legacy-schema files with
*known* events planted at known frames, so tests can assert ground truth
(e.g. "a blink peaks within 2 frames of frame 40") instead of "len(blinks) > 0".
"""

from __future__ import annotations

import numpy as np

NUM_FRAMES = 250
BLINK_FRAMES = (40, 90, 150)  # planted blink peak frames
NOD_RANGE = (170, 215)  # planted oscillatory nod (pitch)
SHAKE_RANGE = (100, 135)  # planted oscillatory shake (yaw)


def build_signals(num_frames: int = NUM_FRAMES, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(num_frames)

    eyelid = 0.30 + rng.normal(0, 0.003, num_frames)
    for peak in BLINK_FRAMES:
        eyelid += 0.45 * np.exp(-0.5 * ((t - peak) / 1.6) ** 2)
    eyelid_params = np.stack([eyelid, eyelid], axis=1)

    pose = rng.normal(0, 0.002, (num_frames, 3))
    nod = slice(*NOD_RANGE)
    shake = slice(*SHAKE_RANGE)
    pose[nod, 0] += 0.09 * np.sin(2 * np.pi * (t[nod] - NOD_RANGE[0]) / 8.0)
    pose[shake, 1] += 0.12 * np.sin(2 * np.pi * (t[shake] - SHAKE_RANGE[0]) / 8.0)

    return {
        "eyelid_params": eyelid_params,
        "pose_params": pose,
        "jaw_pose": rng.normal(0, 0.002, (num_frames, 3)),
        "expression": rng.normal(0, 0.01, (num_frames, 50)),
        "boxes": np.tile(np.array([100.0, 80.0, 300.0, 330.0]), (num_frames, 1)),
        "boxes_scores": np.full(num_frames, 0.95),
        "successful_frames": t.astype(np.int64),
    }


def write_teaser_h5(
    path, num_frames: int = NUM_FRAMES, seed: int = 0, person: str | None = "0"
) -> dict[str, np.ndarray]:
    """Write a legacy-schema TEASER file; returns the arrays written.

    ``person="0"`` writes the person-grouped layout (``/0/flame/...``);
    ``person=None`` writes the flat single-person layout (``/flame/...``).
    """
    import h5py

    sig = build_signals(num_frames, seed)
    with h5py.File(path, "w") as f:
        grp = f.create_group(person) if person is not None else f
        grp.create_dataset("flame/eyelid_params", data=sig["eyelid_params"])
        grp.create_dataset("flame/jaw_pose", data=sig["jaw_pose"])
        grp.create_dataset("flame/expression", data=sig["expression"])
        grp.create_dataset("pose_params", data=sig["pose_params"])
        grp.create_dataset("boxes", data=sig["boxes"])
        grp.create_dataset("boxes_scores", data=sig["boxes_scores"])
        grp.create_dataset("successful_frames", data=sig["successful_frames"])
        f.attrs["fps"] = 25.0
    return sig


def write_nlf_h5(path, num_frames: int = NUM_FRAMES, seed: int = 1) -> None:
    """Write a legacy-schema NLF file with one detection per frame."""
    import h5py

    rng = np.random.default_rng(seed)
    frame_idx = np.stack([np.arange(num_frames), np.ones(num_frames, dtype=np.int64)], axis=1)
    with h5py.File(path, "w") as f:
        f.create_dataset("frame_idx", data=frame_idx)
        f.create_dataset(
            "boxes", data=np.tile(np.array([100.0, 80.0, 300.0, 330.0]), (num_frames, 1))
        )
        f.create_dataset("smplx/leye_pose", data=rng.normal(0, 0.01, (num_frames, 3)))
        f.create_dataset("smplx/reye_pose", data=rng.normal(0, 0.01, (num_frames, 3)))
