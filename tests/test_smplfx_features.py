"""The (T, 184) SMPL-FX feature layout and the VLT fit reader (torch-free)."""

import numpy as np
import pytest

from vlt.metrics.smplfx_features import (
    FEATURE_SLICES,
    NUM_FEATURES,
    ROTATION_DIMS,
    load_smplfx_features,
    smplfx_params_to_features,
)

DIMS = {"body_pose": 63, "left_hand_pose": 45, "right_hand_pose": 45, "jaw_pose": 3,
        "expression": 50, "eyelid_params": 2}  # fmt: skip


def test_slices_tile_the_layout():
    dims = np.arange(NUM_FEATURES)
    assert sorted(np.concatenate([dims[s] for s in FEATURE_SLICES.values()])) == list(dims)
    rotations = [FEATURE_SLICES[k] for k in ("body", "lhand", "rhand", "jaw", "spine")]
    assert ROTATION_DIMS.tolist() == np.concatenate([dims[s] for s in rotations]).tolist()


def test_euler_angles_are_intrinsic_zyx():
    params = {k: np.zeros((1, d)) for k, d in DIMS.items()}
    params["jaw_pose"][:] = [np.pi / 2, 0, np.pi / 2]  # Rz(90) Rx(90): x -> y -> z -> x
    jaw = smplfx_params_to_features(params)[0, FEATURE_SLICES["jaw"]]
    np.testing.assert_allclose(jaw, 2 * np.pi / 3 / np.sqrt(3), atol=1e-6)  # 120 deg, (1, 1, 1)


def test_params_layout():
    params = {k: np.zeros((4, d)) for k, d in DIMS.items() if k != "eyelid_params"}
    params["expression"][:] = np.arange(50.0)
    params["body_pose"][:, 12 * 3 + 2] = 0.5  # joint 12, Euler x-angle -> body feature joint 1, x
    params["body_pose"][:, 5 * 3 + 0] = 0.25  # joint 5 (spine 2), Euler z-angle -> spine joint 1, z
    feats = smplfx_params_to_features(params)
    assert feats.shape == (4, NUM_FEATURES) and feats.dtype == np.float32
    np.testing.assert_allclose(feats[:, FEATURE_SLICES["body"]][:, 3], 0.5, atol=1e-6)
    np.testing.assert_allclose(feats[:, FEATURE_SLICES["spine"]][:, 5], 0.25, atol=1e-6)
    np.testing.assert_array_equal(feats[:, FEATURE_SLICES["expression"]], params["expression"])
    assert not feats[:, FEATURE_SLICES["eyelids"]].any()  # missing eyelids are zero


def test_load_smplfx_features_reads_one_person(tmp_path):
    h5py = pytest.importorskip("h5py")
    rng = np.random.default_rng(0)
    people = [{k: 0.1 * rng.normal(size=(6, d)).astype(np.float32) for k, d in DIMS.items()}
              for _ in range(2)]  # fmt: skip
    path = tmp_path / "clip_smplfx.h5"
    with h5py.File(path, "w") as f:
        f.attrs["fps"] = 50.0
        for key in DIMS:
            f[f"params/smplx/{key}"] = np.stack([p[key] for p in people], axis=1)  # (T, persons, D)
    feats, fps = load_smplfx_features(path, person=1)
    assert fps == 50.0
    np.testing.assert_array_equal(feats, smplfx_params_to_features(people[1]))
