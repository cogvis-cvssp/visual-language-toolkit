"""vlt.metrics.dtw / sign_production on seeded joints (expected: scripts/make_soke_motion_reference.py).

Torch Procrustes columns: tests/gpu/test_soke_motion_pa.py. The ``real`` test compares with SOKE's outputs.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tests import _soke_synthetic as synthetic
from vlt.metrics import dtw
from vlt.metrics.sign_production import (
    SOKE_COLUMN_NAMES,
    UPPER_BODY_IDX,
    apply_soke_protocol,
    resample_to_fps,
    score_clip,
)

EXPECTED = json.loads((Path(__file__).parent / "fixtures/soke_motion_reference.json").read_text())
CLIPS = synthetic.joint_clips()


def _numpy_columns(values: dict) -> dict:
    return {k: v for k, v in values.items() if "PAJPE" not in k}


@pytest.mark.parametrize("case", list(synthetic.JOINT_CASES))
def test_dtw_and_perframe_errors(case):
    x, y, wanted = synthetic.joint_cases()[case]
    want = EXPECTED["cases"][case]
    total, path_len = dtw.dtw_accumulate(dtw.cost_matrix_jpe(x, y, wanted))
    assert dtw.dtw_jpe(x, y, wanted) == total == want["jpe_None"]
    assert (total / path_len, total / len(y)) == (want["jpe_path"], want["jpe_frames"])
    assert dtw.perframe_mpjpe_mm(x, y, wanted) == want["mpjpe"]
    assert dtw.accel_err_mm(x, y, wanted) == want["accel"]
    with pytest.raises(ValueError):
        dtw.dtw_jpe(x[:0], y)


def test_rigid_align():
    # numpy's SVD differs in the last bit between LAPACK builds, so this is to rounding.
    np.testing.assert_allclose(
        dtw.rigid_align(*synthetic.joint_cases()["rigid"][:2]), EXPECTED["rigid"], atol=1e-12
    )
    points = np.random.default_rng(3).normal(size=(12, 3))
    mirrored = points * np.array([1.0, 1.0, -1.0])  # best fit needs the reflection fix
    np.testing.assert_allclose(
        dtw.rigid_align(points, mirrored).mean(0), mirrored.mean(0), atol=1e-12
    )
    zeros = np.zeros((5, 3), np.float16)  # degenerate: 0, not NaN
    assert np.array_equal(dtw.rigid_align(zeros, zeros), zeros)


@pytest.mark.parametrize("name", list(CLIPS))
def test_score_clip_and_soke_protocol(name):
    dataset, clip = CLIPS[name]
    want = EXPECTED["clips"][name]
    assert _numpy_columns(score_clip(clip, all_points_dtw=True)) == _numpy_columns(want["col"])
    ours = score_clip(apply_soke_protocol(clip, dataset, fps=25.0))
    assert _numpy_columns(ours) == _numpy_columns(want["proto"])
    assert ours["DTWNORM_hands"] == (ours["DTWNORM_lhand"] + ours["DTWNORM_rhand"]) / 2
    renamed = {SOKE_COLUMN_NAMES.get(k, k) for k in ours}
    assert {k for k in renamed if "DTW_MPJPE_PA_" in k or "DTW_JPE_" in k} == {
        f"DTW_MPJPE_PA_{p}" for p in ("body", "lhand", "rhand", "hands")
    }


def test_float16_joints_score_like_their_float32_upcast():
    half = {k: v.astype(np.float16) for k, v in CLIPS["clip_c"][1].items()}
    assert score_clip(half) == score_clip({k: v.astype(np.float32) for k, v in half.items()})


@pytest.mark.parametrize(
    "num_ref, dataset, fps, kept",
    [(30, "csl", 25, 40), (500, "csl", 25, 400), (87, "csl", 25, 84), (100, "how2sign", 50, 48)],
)
def test_soke_frame_rules(num_ref, dataset, fps, kept):
    """GT: stretched to 40, squeezed to 400, centrally cropped to a multiple of 4; How2Sign at 24 fps."""
    clip = {"body_rst": np.arange(500), "body_ref": np.arange(num_ref)}
    out = apply_soke_protocol(clip, dataset, fps)
    assert len(out["body_ref"]) == kept and out["body_ref"][0] == (num_ref == 87)
    assert len(out["body_rst"]) == (240 if dataset == "how2sign" else 400)  # generation cap


@pytest.mark.parametrize("ref_fps, kept", [(24.0, 240), (29.97, 192), (30.0, 192)])
def test_soke_rate_rule_runs_once_from_the_native_rate(ref_fps, kept):
    """How2Sign GT: kept whole at 24 fps, subsampled once to 24 fps above it (SOKE's CSV-fps rule)."""
    clip = {"body_rst": np.arange(250), "body_ref": np.arange(240)}
    out = apply_soke_protocol(clip, "how2sign", fps=25.0, ref_fps=ref_fps)
    assert len(out["body_ref"]) == kept and len(out["body_rst"]) == 240


@pytest.mark.parametrize(
    "dataset, ref_len",
    [(None, 250), ("csl", 300), ("phoenix", 300), ("how2sign", 240)],
)
def test_evaluate_clip_scores_soke_protocol_at_native_rate(monkeypatch, dataset, ref_len):
    """With ``dataset`` the joint columns see native frames; without it both sides are at target_fps."""
    from vlt.metrics import body_adapters

    def fake_clip(gen, ref, *_):
        return {"body_rst": gen[:, 0], "body_ref": ref[:, 0]}

    monkeypatch.setattr(body_adapters, "clip_from_features", fake_clip)
    monkeypatch.setattr(
        body_adapters, "score_clip", lambda clip, **_: {k: len(v) for k, v in clip.items()}
    )
    feats = np.arange(300 * 184, dtype=np.float32).reshape(300, 184)
    out = body_adapters.evaluate_clip(feats[:250], feats, fps=30.0, dataset=dataset)
    assert out["body_ref"] == ref_len


@pytest.mark.parametrize("dataset, num_frames", [(None, 250), ("how2sign", 240)])
def test_evaluate_clip_takes_a_separate_reference_rate(monkeypatch, dataset, num_frames):
    """A 10 s output at 25 fps and its 10 s reference at 30 fps keep the same duration."""
    from vlt.metrics import body_adapters

    monkeypatch.setattr(
        body_adapters,
        "clip_from_features",
        lambda gen, ref, *_: {"body_rst": gen[:, 0], "body_ref": ref[:, 0]},
    )
    monkeypatch.setattr(
        body_adapters, "score_clip", lambda clip, **_: {k: len(v) for k, v in clip.items()}
    )
    feats = np.zeros((300, 184), np.float32)
    out = body_adapters.evaluate_clip(feats[:250], feats, fps=25.0, ref_fps=30.0, dataset=dataset)
    assert out == {"body_rst": num_frames, "body_ref": num_frames}


def test_resample_to_fps_keeps_duration():
    feats = np.arange(60.0)[:, None]
    out = resample_to_fps(feats, fps=59.94, target_fps=25.0)
    assert len(out) == 25 and out[0, 0] == 0 and out[-1, 0] >= 57
    assert resample_to_fps(feats, 25.2, 25.0) is feats


@pytest.mark.integration
@pytest.mark.parametrize("index", range(3))
def test_real_clips_match_soke(index):
    from tests import _soke_reference as real

    soke = real.load()
    assert UPPER_BODY_IDX == soke["upper_body_idx"].tolist()
    clip = real.joints(soke, index)
    cropped = apply_soke_protocol(clip, str(soke["clip_datasets"][index]), fps=25.0)
    for group, scored in (("col", clip), ("proto", cropped)):
        ours = {k: v for k, v in _numpy_columns(score_clip(scored)).items() if "_hands" not in k}
        assert ours == _numpy_columns(real.columns(soke, index, group))
    out = score_clip(clip, all_points_dtw=True)
    for part in ("body", "hands", "all"):  # the all-points reference is a float32 torch DTW
        want = real.get(soke, index, f"madis/{part}")
        assert out[f"DTW_JPE_{part}"] == pytest.approx(want, rel=1e-6), part
