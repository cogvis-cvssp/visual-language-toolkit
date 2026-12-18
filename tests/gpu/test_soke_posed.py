"""Posing, face and reconstruction on seeded features (expected: scripts/make_soke_posed_reference.py).

``integration``: needs the licensed SMPL-X and FLAME files (VLT_SMPLX_DIR / VLT_SMPLFX_ASSETS, or
`vlt download-weights smplx flame`). The ``real`` tests compare with SOKE's outputs, bit-exact.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests import _soke_reference as real  # noqa: E402
from tests import _soke_synthetic as synthetic  # noqa: E402
from tests.test_smplfx_features import DIMS  # noqa: E402
from vlt.metrics.body_adapters import (
    clip_from_features,
    evaluate_clip,
    features_to_joints,
)  # noqa: E402
from vlt.metrics.face import COLUMNS, score_face  # noqa: E402
from vlt.metrics.reconstruction import frame_errors, score_reconstruction  # noqa: E402
from vlt.metrics.sign_production import score_clip  # noqa: E402

pytestmark = pytest.mark.integration
PAIRS = synthetic.feature_pairs()


@pytest.fixture(scope="module")
def expected():
    return np.load(Path(__file__).parents[1] / "fixtures" / "soke_posed_reference.npz")


def _group(expected, name: str, group: str) -> dict[str, np.ndarray]:
    prefix = f"{name}/{group}/"
    return {k[len(prefix) :]: expected[k] for k in expected.files if k.startswith(prefix)}


def _posed(rst: np.ndarray, ref: np.ndarray) -> tuple[dict, dict]:
    num_frames = min(len(rst), len(ref))
    return features_to_joints(rst[:num_frames]), features_to_joints(ref[:num_frames])


def _errors(rst: np.ndarray, ref: np.ndarray) -> dict[str, np.ndarray]:
    a, b = _posed(rst, ref)
    return frame_errors(a["body"], b["body"], a["vertices"], b["vertices"])


@pytest.mark.parametrize("name", list(PAIRS))
def test_synthetic_pairs(expected, name):
    _, rst, ref = PAIRS[name]
    clip = clip_from_features(rst, ref)
    for key, joints in clip.items():  # 3 frames; the fixture's machine may differ in the last bits
        want = expected[f"{name}/joints/{key}"]
        np.testing.assert_allclose(joints[[0, len(joints) // 2, -1]], want, rtol=1e-6, atol=1e-6)
    for group, ours in (("col", score_clip(clip, pa=True)), ("face", score_face(rst, ref))):
        want = _group(expected, name, group)
        assert set(ours) == set(want)
        assert all(ours[k] == pytest.approx(float(v), rel=1e-5) for k, v in want.items()), group
    ours, want = _errors(rst, ref), _group(expected, name, "mr")
    assert set(ours) == set(want)
    for key, value in want.items():
        np.testing.assert_allclose(ours[key], value, rtol=1e-5, atol=1e-7, err_msg=key)


def test_spine_is_not_posed():
    """SOKE drops body_pose joints 2, 5, 8 with the lower body: the spine slice changes nothing."""
    from vlt.metrics.face import build_smplfx_layer, face_vertices
    from vlt.metrics.smplfx_features import FEATURE_SLICES

    feats = PAIRS["clip_a"][2]
    flat = feats.copy()
    flat[:, FEATURE_SLICES["spine"]] = 0
    assert np.abs(feats[:, FEATURE_SLICES["spine"]]).max() > 0
    for key, joints in features_to_joints(feats).items():
        np.testing.assert_array_equal(joints, features_to_joints(flat)[key], err_msg=key)
    layer = build_smplfx_layer()
    assert torch.equal(face_vertices(layer, feats), face_vertices(layer, flat))


def test_frame_weighting_and_identity(expected):
    names = ("clip_a", "clip_c")
    want = np.concatenate([expected[f"{n}/mr/MPJPE_PA_body"] for n in names]).astype(np.float64)
    ours = score_reconstruction([_posed(*PAIRS[n][1:]) for n in names])["MPJPE_PA_body"]
    assert ours == pytest.approx(want.mean() * 1000, rel=1e-6)
    with pytest.raises(ValueError):
        frame_errors(*(np.zeros((n, 1, 3)) for n in (2, 3, 3, 3)))
    feats = PAIRS["clip_b"][2]
    assert not any(score_face(feats, feats).values())


def test_evaluate_clip_on_arrays_and_vlt_h5(tmp_path, expected):
    want = float(expected["clip_a/col/DTWNORM_body"])
    assert evaluate_clip(*PAIRS["clip_a"][1:], pa=False)["DTWNORM_body"] == pytest.approx(
        want, rel=1e-5
    )
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "clip_smplfx.h5", "w") as f:
        f.attrs["fps"] = 50.0
        for key, dim in DIMS.items():
            f[f"params/smplx/{key}"] = 0.1 * np.random.default_rng(0).normal(size=(40, 1, dim))
    out = evaluate_clip(tmp_path / "clip_smplfx.h5", tmp_path / "clip_smplfx.h5", pa=False)
    assert out["DTW_JPE_body"] == 0 and out["MPJPE_GT_hands"] == pytest.approx(0, abs=1e-5)


@pytest.mark.parametrize("index", range(3))
def test_real_clips_match_soke(index):
    ref = real.load()
    rst, gt = (real.get(ref, index, f"feats_{s}") for s in ("rst", "ref"))
    clip = clip_from_features(rst, gt)
    for key, value in real.joints(ref, index).items():
        np.testing.assert_array_equal(clip[key], value, err_msg=key)
    theirs = real.columns(ref, index, "col")
    theirs["DTW_PAJPE_UBFIT_body"] = real.get(ref, index, "ubfit")
    ours = score_clip(clip, pa=True)
    assert {k: v for k, v in ours.items() if not k.endswith("_hands")} == theirs
    ours, theirs = score_face(rst, gt), real.columns(ref, index, "face")
    assert [ours[k] for k in COLUMNS] == [theirs[k] for k in COLUMNS]
    ours, theirs = _errors(rst, gt), real.columns(ref, index, "mr")
    assert set(ours) == set(theirs)
    for key, value in theirs.items():
        np.testing.assert_array_equal(ours[key], value, err_msg=key)
