"""Synthetic NLF/WiLoR H5 writers shared by the sltk.indexing tests (torch-free)."""

from __future__ import annotations

import numpy as np


def write_nlf_h5(path, num_frames=30, num_detections=1, person_id=None, primary_person_id=0):
    import h5py

    rng = np.random.default_rng(7)
    keypoints_3d = rng.normal(size=(num_frames, num_detections, 55, 3)).astype(np.float32)
    valid = np.ones((num_frames, num_detections), dtype=bool)
    with h5py.File(path, "w") as f:
        f.create_dataset("keypoints_3d", data=keypoints_3d)
        f.create_dataset("valid", data=valid)
        if person_id is not None:
            f.create_dataset("person_id", data=person_id)
        f.attrs["schema_version"] = 2
        f.attrs["extractor"] = "nlf"
        f.attrs["fps"] = 25.0
        f.attrs["num_frames"] = num_frames
        f.attrs["num_detections"] = num_detections
        f.attrs["keypoint_format"] = "smplx_55"
        if primary_person_id is not None:
            f.attrs["primary_person_id"] = primary_person_id
    return keypoints_3d, valid


def write_wilor_h5(
    path, num_frames=30, num_detections=2, handedness=None, valid=None, person_id=None
):
    import h5py

    rng = np.random.default_rng(11)
    keypoints_3d = rng.normal(size=(num_frames, num_detections, 21, 3)).astype(np.float32)
    if handedness is None:
        # slot 0 -> left(0), slot 1 -> right(1) by default
        handedness = np.tile(np.arange(num_detections, dtype=np.int8) % 2 * 0, (num_frames, 1))
        handedness = np.zeros((num_frames, num_detections), dtype=np.int8)
        for d in range(num_detections):
            handedness[:, d] = 0 if d == 0 else 1
    if valid is None:
        valid = np.ones((num_frames, num_detections), dtype=bool)
    with h5py.File(path, "w") as f:
        f.create_dataset("keypoints_3d", data=keypoints_3d)
        f.create_dataset("valid", data=valid)
        f.create_dataset("handedness", data=handedness.astype(np.int8))
        if person_id is not None:
            f.create_dataset("person_id", data=person_id)
        f.attrs["schema_version"] = 2
        f.attrs["extractor"] = "wilor"
        f.attrs["fps"] = 25.0
        f.attrs["num_frames"] = num_frames
        f.attrs["num_detections"] = num_detections
        f.attrs["keypoint_format"] = "mano_21"
    return keypoints_3d, handedness, valid
