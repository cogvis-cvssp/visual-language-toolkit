"""Torch-free tests for the SignSeek port: preprocessing, pose loader, retrieval
metrics, gloss ranking / dictionary building, glossing the segments of a continuous
video and the ``vlt retrieve`` CLI (with a fake embedder). They run on CI, which
installs no torch."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from click.testing import CliRunner

from tests._signseek_h5 import (
    BODY,
    LEFT_WRIST,
    NOSE_TIP,
    RIGHT_WRIST,
    synth_pose,
    write_rtmpose_h5,
    write_signseek_h5,
)

FIXTURE = Path(__file__).parent / "fixtures" / "signseek_reference.npz"
PARTS = ("body", "left", "right", "face_all")


# ---------------------------------------------------------------------------
# Import hygiene (subprocess: a clean interpreter, no torch, no weights lookup)
# ---------------------------------------------------------------------------


def _run(code: str, tmp_path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "VLT_WEIGHTS_DIR": str(tmp_path / "empty_cache"),
        "VLT_AUTO_DOWNLOAD": "0",
    }
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


@pytest.mark.parametrize(
    "module",
    [
        "vlt",
        "vlt.embedding",
        "vlt.embedding.signseek",
        "vlt.embedding.signseek.preprocessing",
        "vlt.embedding.signseek.h5_loader",
        "vlt.embedding.signseek.retrieval",
        "vlt.embedding.signseek.weights",
        "vlt.embedding.signseek.embedder",
        "vlt.metrics.retrieval",
        "vlt.segmentation.segments_json",
        "vlt.cli.main",
    ],
)
def test_import_is_torch_free_and_resolves_no_weights(module, tmp_path):
    proc = _run(
        f"""
        import sys
        import vlt.extraction.weights as w

        def boom(*args, **kwargs):
            raise AssertionError(f"get_weight_path called at import: {{args}}")

        w.get_weight_path = boom
        import {module}
        assert "torch" not in sys.modules, "importing {module} pulled in torch"
        """,
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / "empty_cache").exists(), "import touched the weights cache"


def test_registry_lists_signseek_without_torch(tmp_path):
    proc = _run(
        """
        import sys
        from vlt.embedding import (
            BasePoseEmbedder, SignSeekEmbedderConfig, get_embedder_class, list_embedders,
        )

        assert "signseek" in list_embedders()
        emb_cls, cfg_cls = get_embedder_class("signseek")
        assert issubclass(emb_cls, BasePoseEmbedder)
        cfg = cfg_cls(device="cpu")
        assert cfg.weights_dir is None and cfg.batch_size == 1 and cfg.max_frames == 256
        assert cfg.dtype == "fp32"
        try:
            cfg_cls(device="cpu", dtype="int8")
            raise SystemExit("an unknown dtype was accepted")
        except ValueError:
            pass
        assert "torch" not in sys.modules
        """,
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_get_spotter_rejects_pose_embedder_without_importing_torch(tmp_path):
    proc = _run(
        """
        import sys
        from vlt.embedding import get_spotter

        try:
            get_spotter("signrep", embedder="signseek")
            raise SystemExit("a pose embedder was accepted")
        except TypeError as e:
            assert "embeds pose clips" in str(e)
        assert "torch" not in sys.modules
        """,
        tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_get_spotter_rejects_pose_embedder_before_loading_anything():
    from vlt.embedding import get_spotter

    with pytest.raises(TypeError, match="embeds pose clips"):
        get_spotter("signrep", embedder="signseek")

    with pytest.raises(TypeError, match="vlt retrieve"):
        get_spotter("signseek")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference():
    assert FIXTURE.exists(), "tests/fixtures/signseek_reference.npz is committed with the tests"
    return np.load(FIXTURE)


def _clip_names(ref):
    return sorted({k.split("/")[0] for k in ref.files if k.startswith("clip")})


def test_preprocessing_matches_original_on_fixture(reference):
    from vlt.embedding.signseek import preprocess_clip

    names = _clip_names(reference)
    assert len(names) >= 5
    for name in names:
        out = preprocess_clip(reference[f"{name}/raw_kp"], reference[f"{name}/raw_score"])
        assert set(out) == set(PARTS)
        for part in PARTS:
            expected = reference[f"{name}/in_{part}"]
            assert out[part].dtype == np.float32
            assert out[part].shape == expected.shape
            np.testing.assert_allclose(out[part], expected, atol=1e-6, err_msg=f"{name}/{part}")


def test_preprocessing_shapes():
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(11)
    out = preprocess_clip(kp, sc)
    assert {p: out[p].shape for p in PARTS} == {
        "body": (11, 9, 3),
        "left": (11, 21, 3),
        "right": (11, 21, 3),
        "face_all": (11, 18, 3),
    }
    assert all(np.abs(a).max() <= 1.0 for a in out.values())


def test_fewer_than_four_valid_body_points_gives_zeros():
    from vlt.embedding.signseek import has_enough_body_points, preprocess_clip

    kp, sc = synth_pose(8)
    sc[:, BODY] = 0.1  # no confident body joint anywhere
    assert not has_enough_body_points(sc)
    assert all(not a.any() for a in preprocess_clip(kp, sc).values())

    sc[0, BODY[:3]] = 0.9  # three confident points: still fewer than 4
    assert not has_enough_body_points(sc)
    assert all(not a.any() for a in preprocess_clip(kp, sc).values())

    sc[0, BODY[:4]] = 0.9  # four: the clip is usable
    assert has_enough_body_points(sc)
    assert preprocess_clip(kp, sc)["body"].any()


def test_degenerate_bounding_box_gives_zeros():
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(5)
    kp[:, BODY] = 200.0  # confident body points, all in one place: scale 0
    assert all(not a.any() for a in preprocess_clip(kp, sc).values())


def test_scores_above_one_are_clipped():
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(6)
    sc[:] = 1.7
    out = preprocess_clip(kp, sc)
    for part in PARTS:
        conf = out[part][..., 2]
        assert conf.max() == 1.0 and conf.min() == 1.0


def test_single_frame_clip():
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(1)
    out = preprocess_clip(kp, sc)
    assert out["body"].shape == (1, 9, 3)
    assert out["body"].any()


def test_empty_clip_raises():
    from vlt.embedding.signseek import preprocess_clip

    with pytest.raises(ValueError, match="empty clip"):
        preprocess_clip(np.zeros((0, 133, 2), np.float32), np.zeros((0, 133), np.float32))


def test_bad_shapes_raise():
    from vlt.embedding.signseek import preprocess_clip, split_keypoints

    kp, sc = synth_pose(4)
    with pytest.raises(ValueError, match=r"\(T, 133, 2\)"):
        preprocess_clip(kp[:, :100], sc[:, :100])
    with pytest.raises(ValueError, match="scores"):
        preprocess_clip(kp, sc[:, :50])
    with pytest.raises(ValueError, match=r"\(T, 133, 3\)"):
        split_keypoints(kp)  # 2 channels, not x/y/confidence


def test_split_keypoints_zeroes_non_finite():
    from vlt.embedding.signseek import split_keypoints

    kp, sc = synth_pose(3)
    arr = np.concatenate([kp, sc[..., None]], axis=-1)
    arr[1, 5] = np.nan
    xy, scores = split_keypoints(arr)
    assert xy.dtype == scores.dtype == np.float32
    assert not xy[1, 5].any() and scores[1, 5] == 0
    np.testing.assert_array_equal(xy[0], kp[0])


def test_sample_frames_short_clip_uses_all_frames():
    from vlt.embedding.signseek import sample_frames

    np.testing.assert_array_equal(sample_frames(10), np.arange(10))
    np.testing.assert_array_equal(sample_frames(256), np.arange(256))
    assert len(sample_frames(0)) == 0


def test_sample_frames_long_clip_is_deterministic_sorted_and_even():
    from vlt.embedding.signseek import sample_frames

    for total in (257, 300, 1000):
        idx = sample_frames(total)
        assert len(idx) == 256 and (np.diff(idx) > 0).all()  # sorted, unique
        assert idx[0] == 0 and idx[-1] == total - 1
        np.testing.assert_array_equal(idx, sample_frames(total))
    np.testing.assert_array_equal(
        sample_frames(100, max_frames=10), np.rint(np.linspace(0, 99, 10)).astype(int)
    )
    with pytest.raises(ValueError):
        sample_frames(10, max_frames=0)


def _vlt_extract(kp, sc, thr=0.3, zero_coords=True):
    """What ``vlt extract rtmpose --kpt-thr thr`` stores: low-confidence joints
    are zeroed (``zero_coords``: x, y and score; otherwise the score only)."""
    kp, sc = kp.copy(), sc.copy()
    low = sc < thr
    if zero_coords:
        kp[low] = 0.0
    sc[low] = 0.0
    return kp, sc


def test_clip_prezeroed_at_threshold_gives_identical_inputs():
    """VLT zeroes joints below kpt_thr; SignSeek zeroes those at or below 0.3 itself,
    so a file extracted at 0.3 preprocesses identically, provided the joints that
    anchor the hand / face coordinates (wrists, nose tip) are confident."""
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(30, seed=3, low_score=0.0)
    sc[:, [LEFT_WRIST, RIGHT_WRIST, NOSE_TIP]] = 0.9
    sc[:5, 20] = np.float32(0.3)  # exactly at the threshold: dropped by both
    expected = preprocess_clip(kp, sc)
    assert (sc <= 0.3).any() and (sc < 0.3).any()

    for zero_coords in (True, False):
        got = preprocess_clip(*_vlt_extract(kp, sc, zero_coords=zero_coords))
        for part in PARTS:
            np.testing.assert_array_equal(got[part], expected[part])


def test_zeroed_wrist_coordinates_change_the_hand_input():
    """Known limitation, pinned so it is not forgotten: SignSeek makes hands
    wrist-relative using the wrist's coordinates *even when its confidence is low*,
    but VLT extraction zeroes a low-confidence joint's coordinates too. Frames where
    a wrist is below threshold while other hand joints are not therefore differ."""
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(10, seed=4)
    sc[:, LEFT_WRIST] = 0.1
    original = preprocess_clip(kp, sc)
    extracted = preprocess_clip(*_vlt_extract(kp, sc))
    assert not np.array_equal(original["left"], extracted["left"])
    np.testing.assert_array_equal(original["right"], extracted["right"])  # untouched hand


def test_invariant_to_translation_and_uniform_scale_only():
    from vlt.embedding.signseek import preprocess_clip

    kp, sc = synth_pose(12, seed=5)
    base = preprocess_clip(kp, sc)
    same = preprocess_clip(kp * 2.5 + np.array([40.0, -75.0], np.float32), sc)
    anisotropic = preprocess_clip(kp * np.array([2.0, 0.5], np.float32), sc)
    for part in PARTS:
        np.testing.assert_allclose(same[part], base[part], atol=1e-4)
    assert not np.allclose(anisotropic["body"], base["body"], atol=1e-2)


# ---------------------------------------------------------------------------
# Pose loader
# ---------------------------------------------------------------------------


def test_signseek_format_reads_only_num_frames_rows(tmp_path):
    """Like SignSeek's reader: padded/preallocated datasets are cut to attrs['num_frames']."""
    from vlt.embedding.signseek import PoseClips

    kp, sc = write_signseek_h5(tmp_path / "pad.h5", T=20, num_frames=12)
    poses = PoseClips(tmp_path / "pad.h5")
    assert poses.num_frames == 12
    got_kp, got_sc = poses.clip()
    np.testing.assert_array_equal(got_kp, kp[:12])
    np.testing.assert_array_equal(got_sc, sc[:12])
    # a one-element array attribute (what h5py stores for a list) reads like the scalar
    kp2, _ = write_signseek_h5(tmp_path / "arr.h5", T=10, num_frames=np.array([6]))
    assert PoseClips(tmp_path / "arr.h5").num_frames == 6
    # a num_frames larger than the data (or missing) falls back to all rows
    write_signseek_h5(tmp_path / "over.h5", T=8, num_frames=30)
    assert PoseClips(tmp_path / "over.h5").num_frames == 8


def test_signseek_format(tmp_path):
    from vlt.embedding.signseek import PoseClips

    kp, sc = write_signseek_h5(tmp_path / "a.h5", T=12)
    poses = PoseClips(tmp_path / "a.h5")
    assert poses.format == "signseek"
    assert (poses.num_frames, poses.num_persons, poses.default_person()) == (12, 1, 0)
    assert poses.fps is None and poses.kpt_thr is None
    got_kp, got_sc = poses.clip()
    np.testing.assert_array_equal(got_kp, kp)
    np.testing.assert_array_equal(got_sc, sc)
    assert got_kp.dtype == got_sc.dtype == np.float32


def test_signseek_format_records_fps_when_present(tmp_path):
    from vlt.embedding.signseek import PoseClips

    write_signseek_h5(tmp_path / "a.h5", T=5, fps=30.0)
    assert PoseClips(tmp_path / "a.h5").fps == 30.0


def test_vlt_rtmpose_format(tmp_path):
    from vlt.embedding.signseek import PoseClips

    full = write_rtmpose_h5(tmp_path / "r.h5", T=9, N=1, kpt_thr=0.5)
    poses = PoseClips(tmp_path / "r.h5")
    assert poses.format == "vlt_rtmpose"
    assert (poses.num_frames, poses.num_persons, poses.fps, poses.kpt_thr) == (9, 1, 25.0, 0.5)
    kp, sc = poses.clip()
    np.testing.assert_array_equal(kp, full[:, 0, :, :2])
    np.testing.assert_array_equal(sc, full[:, 0, :, 2])


def test_canonical_schema_rtmpose_file_reads_like_the_legacy_one(tmp_path):
    """An RTMPose file re-saved in the canonical schema (DetectionSequence.save) gives the same clips."""
    from vlt.embedding.signseek import PoseClips
    from vlt.io.detections import load_detections

    write_rtmpose_h5(tmp_path / "legacy.h5", T=9, N=2, absent={1: [3]})
    load_detections(tmp_path / "legacy.h5").save(tmp_path / "v2.h5")
    legacy, v2 = PoseClips(tmp_path / "legacy.h5"), PoseClips(tmp_path / "v2.h5")
    assert v2.format == "vlt_rtmpose" and (v2.num_frames, v2.num_persons) == (9, 2)
    for got, want in zip(v2.clip(), legacy.clip()):
        np.testing.assert_array_equal(got, want)


def test_clip_end_is_inclusive_and_clamped(tmp_path):
    from vlt.embedding.signseek import PoseClips

    kp, sc = write_signseek_h5(tmp_path / "a.h5", T=10)
    poses = PoseClips(tmp_path / "a.h5")
    got, got_sc = poses.clip(2, 5)
    assert got.shape[0] == 4  # frames 2, 3, 4, 5
    np.testing.assert_array_equal(got, kp[2:6])
    np.testing.assert_array_equal(got_sc, sc[2:6])
    np.testing.assert_array_equal(poses.clip(7, 99)[0], kp[7:])  # clamped to the file
    np.testing.assert_array_equal(poses.clip(-5, 1)[0], kp[:2])
    assert poses.clip(9, 9)[0].shape[0] == 1
    np.testing.assert_array_equal(poses.clip(end=3)[0], kp[:4])
    np.testing.assert_array_equal(poses.clip(start=8)[0], kp[8:])


def test_clip_returns_copies(tmp_path):
    from vlt.embedding.signseek import PoseClips

    write_signseek_h5(tmp_path / "a.h5", T=4)
    poses = PoseClips(tmp_path / "a.h5")
    first = poses.clip()[0]
    first[:] = 0
    assert poses.clip()[0].any()


def test_empty_range_and_bad_person_raise(tmp_path):
    from vlt.embedding.signseek import PoseClips

    write_signseek_h5(tmp_path / "a.h5", T=10)
    poses = PoseClips(tmp_path / "a.h5")
    with pytest.raises(ValueError, match="empty frame range"):
        poses.clip(20, 30)
    with pytest.raises(ValueError, match="empty frame range"):
        poses.clip(5, 2)
    with pytest.raises(ValueError, match="person 1 out of range"):
        poses.clip(person=1)


def test_person_selection_most_valid_frames_with_tie_to_lowest(tmp_path):
    from vlt.embedding.signseek import PoseClips

    full = write_rtmpose_h5(tmp_path / "a.h5", T=8, N=3, absent={0: [0, 1, 2], 2: [7]})
    poses = PoseClips(tmp_path / "a.h5")
    assert poses.num_persons == 3
    assert poses.default_person() == 1  # slot 1 is always present; 0 and 2 miss frames
    np.testing.assert_array_equal(poses.clip()[0], full[:, 1, :, :2])
    np.testing.assert_array_equal(poses.clip(person=2)[0][:7], full[:7, 2, :, :2])

    write_rtmpose_h5(tmp_path / "tie.h5", T=6, N=2, absent={0: [0], 1: [5]})
    assert PoseClips(tmp_path / "tie.h5").default_person() == 0  # 5 valid frames each


def test_absent_person_frames_become_zeros(tmp_path):
    from vlt.embedding.signseek import PoseClips

    write_rtmpose_h5(tmp_path / "a.h5", T=6, N=1, absent={0: [2, 3]})
    kp, sc = PoseClips(tmp_path / "a.h5").clip()
    assert not kp[2:4].any() and not sc[2:4].any()
    assert np.isfinite(kp).all() and kp[0].any()


def test_file_is_read_once(tmp_path, monkeypatch):
    from vlt.embedding.signseek import PoseClips

    write_rtmpose_h5(tmp_path / "r.h5", T=20, N=2)
    write_signseek_h5(tmp_path / "s.h5", T=20)

    import vlt.io.detections as detections

    detection_calls = []
    real_load = detections.load_detections
    monkeypatch.setattr(
        detections, "load_detections", lambda p: detection_calls.append(p) or real_load(p)
    )
    opens = []
    real_file = h5py.File
    monkeypatch.setattr(h5py, "File", lambda *a, **k: opens.append(a[0]) or real_file(*a, **k))

    for name in ("r.h5", "s.h5"):
        opens.clear()
        poses = PoseClips(tmp_path / name)
        assert len(opens) == 1  # opened once, not again to load the detections
        for lo in range(0, 20, 4):  # five segments of the same file
            poses.clip(lo, lo + 3)
        poses.clip(person=0)
        assert len(opens) == 1  # clips come from memory
        assert detection_calls == []


def test_unfiltered_rtmpose_file_is_rejected(tmp_path):
    from vlt.embedding.signseek import PoseClips

    write_rtmpose_h5(tmp_path / "u.h5", T=4, N=2, filtered=False)
    with pytest.raises(ValueError, match="unfiltered"):
        PoseClips(tmp_path / "u.h5")


def test_wrong_keypoint_count_is_rejected(tmp_path):
    from vlt.embedding.signseek import PoseClips

    with h5py.File(tmp_path / "s17.h5", "w") as f:
        f.create_dataset("keypoints", data=np.zeros((5, 17, 2), np.float32))
        f.create_dataset("keypoint_scores", data=np.zeros((5, 17), np.float32))
    with pytest.raises(ValueError, match="133"):
        PoseClips(tmp_path / "s17.h5")

    with h5py.File(tmp_path / "r17.h5", "w") as f:
        f.attrs["extractor"] = "rtmpose"
        f.create_dataset("keypoints", data=np.zeros((5, 1, 17, 3), np.float32))
    with pytest.raises(ValueError, match="133"):
        PoseClips(tmp_path / "r17.h5")

    with h5py.File(tmp_path / "noscore.h5", "w") as f:
        f.attrs["extractor"] = "rtmpose"
        f.create_dataset("keypoints", data=np.zeros((5, 1, 133, 2), np.float32))
    with pytest.raises(ValueError, match="scores"):
        PoseClips(tmp_path / "noscore.h5")


def test_unrecognised_missing_and_empty_files(tmp_path):
    from vlt.embedding.signseek import PoseClips

    with h5py.File(tmp_path / "other.h5", "w") as f:
        f.create_dataset("poses", data=np.zeros((5, 75, 3), np.float32))
    with pytest.raises(ValueError, match="not a recognised pose file"):
        PoseClips(tmp_path / "other.h5")
    with pytest.raises(FileNotFoundError):
        PoseClips(tmp_path / "nope.h5")
    write_signseek_h5(
        tmp_path / "empty.h5",
        kp=np.zeros((0, 133, 2), np.float32),
        sc=np.zeros((0, 133), np.float32),
    )
    with pytest.raises(ValueError, match="no frames"):
        PoseClips(tmp_path / "empty.h5")
    with h5py.File(tmp_path / "mismatch.h5", "w") as f:
        f.create_dataset("keypoints", data=np.zeros((5, 133, 2), np.float32))
        f.create_dataset("keypoint_scores", data=np.zeros((4, 133), np.float32))
    with pytest.raises(ValueError, match="does not match"):
        PoseClips(tmp_path / "mismatch.h5")


def test_clip_without_body_points_warns_naming_file_and_frames(tmp_path, caplog):
    from vlt.embedding.signseek import PoseClips

    kp, sc = synth_pose(10)
    sc[:, BODY] = 0.0
    write_signseek_h5(tmp_path / "low.h5", kp=kp, sc=sc)
    poses = PoseClips(tmp_path / "low.h5")
    with caplog.at_level(logging.WARNING, logger="vlt.embedding.signseek.h5_loader"):
        got_kp, _ = poses.clip(2, 6)  # warns, does not raise
    assert got_kp.shape[0] == 5
    assert "low.h5" in caplog.text and "frames 2-6" in caplog.text


def test_normalised_keypoints_are_rescaled_when_resolution_known(tmp_path, caplog):
    from vlt.embedding.signseek import PoseClips

    kp = np.stack([synth_pose(6)[0] for _ in range(1)], axis=1)  # (6, 1, 133, 2) pixels
    unit = (kp - kp.min()) / (kp.max() - kp.min())  # [0, 1] per frame stack
    arr = np.concatenate([unit, np.full((6, 1, 133, 1), 0.9, np.float32)], axis=-1)
    write_rtmpose_h5(tmp_path / "n.h5", T=6, kp=arr.astype(np.float32), resolution=(480, 640))
    with caplog.at_level(logging.INFO, logger="vlt.embedding.signseek.h5_loader"):
        got, _ = PoseClips(tmp_path / "n.h5").clip()
    np.testing.assert_allclose(got[..., 0], unit[:, 0, :, 0] * 640, rtol=1e-5)  # x * W
    np.testing.assert_allclose(got[..., 1], unit[:, 0, :, 1] * 480, rtol=1e-5)  # y * H
    assert "scaled to pixels" in caplog.text


def test_normalised_keypoints_without_resolution_warn(tmp_path, caplog):
    from vlt.embedding.signseek import PoseClips

    kp, sc = synth_pose(6)
    unit = (kp - kp.min()) / (kp.max() - kp.min())
    write_signseek_h5(tmp_path / "n.h5", kp=unit.astype(np.float32), sc=sc)
    with caplog.at_level(logging.WARNING, logger="vlt.embedding.signseek.h5_loader"):
        got, _ = PoseClips(tmp_path / "n.h5").clip()
    np.testing.assert_allclose(got, unit, rtol=1e-6)  # left as is
    assert "normalised" in caplog.text and "n.h5" in caplog.text


def test_pixel_keypoints_do_not_trigger_the_normalised_warning(tmp_path, caplog):
    from vlt.embedding.signseek import PoseClips

    write_signseek_h5(tmp_path / "p.h5", T=6)
    with caplog.at_level(logging.WARNING, logger="vlt.embedding.signseek.h5_loader"):
        PoseClips(tmp_path / "p.h5")
    assert "normalised" not in caplog.text


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def _brute_force_ranks(q, ql, g, gl):
    """Per-query rank of the true class, written independently (loops, no numpy tricks)."""
    qn = q / np.linalg.norm(q, axis=1, keepdims=True)
    gn = g / np.linalg.norm(g, axis=1, keepdims=True)
    classes = sorted(set(gl))
    ranks = []
    for vec, label in zip(qn, ql):
        score = {c: max(float(vec @ gv) for gv, lab in zip(gn, gl) if lab == c) for c in classes}
        order = sorted(classes, key=lambda c: -score[c])
        ranks.append(order.index(label) if label in score else -1)
    return np.array(ranks)


def test_metrics_hand_computed_case():
    from vlt.metrics import class_ranks, class_retrieval_metrics

    # class A has two clips, B and C one each
    gallery = np.array([[1, 0], [0.8, 0.6], [0, 1], [-1, 0]], float)
    glabels = ["A", "A", "B", "C"]
    queries = np.array([[0, 1], [1, 0], [-1, 0], [0.6, 0.8]], float)
    qlabels = ["B", "B", "C", "Z"]  # Z is not in the gallery

    # q0: A=.6 B=1 C=0 -> B rank 0; q1: A=1 B=0 C=-1 -> B rank 1; q2: C rank 0; q3: absent
    np.testing.assert_array_equal(class_ranks(queries, qlabels, gallery, glabels), [0, 1, 0, -1])

    m = class_retrieval_metrics(queries, qlabels, gallery, glabels, ks=(1, 2, 5))
    assert set(m) == {"R@1", "R@2", "R@5", "MRR", "DCG"}
    assert m["R@1"] == pytest.approx(2 / 4)
    assert m["R@2"] == pytest.approx(3 / 4)
    assert m["R@5"] == pytest.approx(3 / 4)  # the absent class stays a miss, in the denominator
    assert m["MRR"] == pytest.approx((1 + 1 / 2 + 1 + 0) / 4)
    assert m["DCG"] == pytest.approx((1 + 1 / np.log2(3) + 1 + 0) / 4)


def test_metrics_default_cutoffs_and_range():
    from vlt.metrics import class_retrieval_metrics

    rng = np.random.default_rng(0)
    g = rng.normal(size=(30, 8))
    m = class_retrieval_metrics(g, list(range(30)), g, list(range(30)))
    assert set(m) == {"R@1", "R@5", "R@10", "MRR", "DCG"}
    assert all(v == pytest.approx(1.0) for v in m.values())  # every query is its own clip
    assert all(0.0 <= v <= 1.0 for v in m.values())


def test_metrics_reject_labels_of_different_kinds():
    from vlt.metrics import class_retrieval_metrics

    g = np.eye(2)
    with pytest.raises(ValueError, match="different kinds"):
        class_retrieval_metrics(g, [1, 2], g, ["1", "2"])
    with pytest.raises(ValueError, match="different kinds"):
        class_retrieval_metrics(g, ["1", "2"], g, [1, 2])
    class_retrieval_metrics(g, np.array([1, 2]), g, [1.0, 2.0])  # numbers of any type mix
    # object arrays (pandas, JSON) of numbers are numbers, not a different kind
    m = class_retrieval_metrics(g, np.array([1, 2], dtype=object), g, [1, 2])
    assert m["R@1"] == 1.0
    m = class_retrieval_metrics(g, [1, 2], g, np.array([1, 2], dtype=object))
    assert m["R@1"] == 1.0
    with pytest.raises(ValueError, match="different kinds"):
        class_retrieval_metrics(g, np.array(["1", "2"], dtype=object), g, [1, 2])


def test_metrics_all_queries_absent_is_zero():
    from vlt.metrics import class_retrieval_metrics

    g = np.eye(3)
    m = class_retrieval_metrics(g, ["x", "y", "z"], g, ["a", "b", "c"])
    assert all(v == 0.0 for v in m.values())


def test_metrics_normalise_internally():
    from vlt.metrics import class_retrieval_metrics

    rng = np.random.default_rng(1)
    g, q = rng.normal(size=(40, 6)), rng.normal(size=(15, 6))
    gl, ql = list(rng.integers(0, 8, 40)), list(rng.integers(0, 8, 15))
    a = class_retrieval_metrics(q, ql, g, gl)
    b = class_retrieval_metrics(q * 7.0, ql, g * 0.3, gl)
    assert a == pytest.approx(b)


@pytest.mark.parametrize("n_queries", [1, 1023, 1024, 1025, 2100])  # around the chunk size
def test_metrics_match_brute_force(n_queries):
    from vlt.metrics import class_ranks

    rng = np.random.default_rng(n_queries)
    g = rng.normal(size=(60, 5)).astype(np.float32)
    gl = [f"c{i}" for i in rng.integers(0, 9, 60)]
    q = rng.normal(size=(n_queries, 5)).astype(np.float32)
    ql = [f"c{i}" for i in rng.integers(0, 11, n_queries)]  # c9, c10 absent
    np.testing.assert_array_equal(class_ranks(q, ql, g, gl), _brute_force_ranks(q, ql, g, gl))


def test_metrics_match_original_signseek_implementation():
    """Reference values from SignSeek's ``utils.retrieval.evaluate_retrieval`` (commit
    e5b5151, identity encoder, CPU) on this exact data. It reports R@K in percent and
    has no R@10; R@10 is checked against the brute-force reference instead."""
    from vlt.metrics import class_retrieval_metrics

    rng = np.random.default_rng(3)
    g = rng.normal(size=(400, 16)).astype(np.float32)
    gl = rng.integers(0, 40, 400)
    q = rng.normal(size=(150, 16)).astype(np.float32)
    ql = rng.integers(0, 45, 150)  # classes 40-44 are absent from the gallery
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    m = class_retrieval_metrics(q, ql, g, gl, ks=(1, 5, 10))
    assert m["R@1"] == pytest.approx(4.0 / 100)
    assert m["R@5"] == pytest.approx(12.0 / 100)
    assert m["MRR"] == pytest.approx(0.11639536744707864, abs=1e-6)
    assert m["DCG"] == pytest.approx(0.2628955918174329, abs=1e-6)
    ranks = _brute_force_ranks(q, list(ql), g, list(gl))
    assert m["R@10"] == pytest.approx(np.mean((ranks >= 0) & (ranks < 10)))


def test_metrics_ties_are_deterministic():
    from vlt.metrics import class_ranks

    g = np.array([[1.0, 0], [1.0, 0], [1.0, 0]])  # identical clips, classes a < b < c
    ranks = class_ranks(g[:1].repeat(3, 0), ["a", "b", "c"], g, ["a", "b", "c"])
    np.testing.assert_array_equal(ranks, [0, 1, 2])  # equal scores keep class order


def test_metrics_validate_inputs():
    from vlt.metrics import class_retrieval_metrics

    g = np.eye(3)
    with pytest.raises(ValueError, match="labels"):
        class_retrieval_metrics(g, ["a"], g, ["a", "b", "c"])
    with pytest.raises(ValueError, match="dimensions differ"):
        class_retrieval_metrics(np.eye(2), ["a", "b"], g, ["a", "b", "c"])
    with pytest.raises(ValueError, match="N >= 1"):
        class_retrieval_metrics(np.zeros((0, 3)), [], g, ["a", "b", "c"])
    with pytest.raises(ValueError, match="positive"):
        class_retrieval_metrics(g, ["a", "b", "c"], g, ["a", "b", "c"], ks=(0,))


# ---------------------------------------------------------------------------
# Retrieval library: stems, glosses, ranking, dictionary building
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    """Embeds a clip as the unit vector along the mean of joint 0's (x, y), so tests
    control similarity through the first joint's position."""

    embedding_dim = 2

    def __init__(self, sha: str = "a" * 64):
        self.weights_sha256 = sha
        self.config = SimpleNamespace(max_frames=256, dtype="fp32")
        self.embedded = 0  # clips embedded so far
        self.kwargs: dict = {}

    def embed_batch(self, clips, batch_size=1):
        self.embedded += len(clips)
        vecs = [kp[:, 0, :].mean(axis=0) for kp, _ in clips]
        return np.stack([v / np.linalg.norm(v) for v in vecs]).astype(np.float32)


def _angle_clip(path, degrees: float, T: int = 10, seed: int = 0):
    """A SignSeek-layout file whose joint 0 sits at the given angle."""
    kp, sc = synth_pose(T, seed)
    theta = np.deg2rad(degrees)
    kp[:, 0, :] = 100.0 * np.array([np.cos(theta), np.sin(theta)], np.float32)
    write_signseek_h5(path, kp=kp, sc=sc)


def test_pose_stem():
    from vlt.embedding.signseek.retrieval import pose_stem

    assert pose_stem("dir/HOUSE-12.h5") == "HOUSE-12"
    assert pose_stem("HOUSE-12_rtmpose.h5") == "HOUSE-12"
    assert pose_stem("clip.H5") == "clip"
    assert pose_stem("a_rtmpose_b.h5") == "a_rtmpose_b"


def test_find_pose_files(tmp_path):
    from vlt.embedding.signseek.retrieval import find_pose_files

    (tmp_path / "d" / "sub").mkdir(parents=True)
    for p in ("d/b.h5", "d/a.h5", "d/sub/c.h5", "single.h5"):
        (tmp_path / p).write_bytes(b"")
    (tmp_path / "d" / "notes.txt").write_text("x")
    files = find_pose_files([tmp_path / "d", tmp_path / "single.h5", tmp_path / "d" / "a.h5"])
    assert [f.name for f in files] == ["a.h5", "b.h5", "c.h5", "single.h5"]  # sorted, de-duplicated
    with pytest.raises(FileNotFoundError):
        find_pose_files([tmp_path / "missing"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No .h5 files"):
        find_pose_files([tmp_path / "empty"])


def test_gloss_csv_and_gloss_of(tmp_path):
    from vlt.embedding.signseek.retrieval import gloss_of, load_gloss_csv

    csv = tmp_path / "g.csv"
    csv.write_text("stem,gloss\nHOUSE-12_rtmpose, HOME \nCAT-1,CAT\n")
    gmap = load_gloss_csv(csv)
    assert gmap == {"HOUSE-12": "HOME", "CAT-1": "CAT"}
    assert gloss_of("HOUSE-12", gmap) == "HOME"
    assert gloss_of("DOG-3", gmap) == "DOG"  # not in the CSV: stem without numeric suffix
    assert gloss_of("ADDRESS2-5675") == "ADDRESS2"
    assert gloss_of("plain") == "plain"
    # SignSeek's naming: `_<suffix>` for further entries, `-` inside multi-word glosses
    assert gloss_of("LOOK") == "LOOK"
    assert gloss_of("LOOK_2") == "LOOK"
    assert gloss_of("THANK-YOU") == "THANK-YOU"
    assert gloss_of("THANK-YOU_3") == "THANK-YOU"
    assert gloss_of("COVID-19_2") == "COVID-19"  # `_<n>` only drops the `_<n>`
    assert gloss_of("HOUSE-12_2") == "HOUSE-12"
    assert gloss_of("THANK_YOU-12") == "THANK_YOU"  # as parse_gloss_name: only `-<digits>`
    assert gloss_of("video_name") == "video_name"  # `_` is not a separator unless numeric
    assert gloss_of("_2") == "_2"  # never an empty gloss
    assert gloss_of("LOOK_2", {"LOOK_2": "SEE"}) == "SEE"  # the CSV still wins
    (tmp_path / "bad.csv").write_text("name,label\na,b\n")
    with pytest.raises(ValueError, match="'stem' and 'gloss'"):
        load_gloss_csv(tmp_path / "bad.csv")


def _store(entries):
    """EmbeddingStore of ``(stem, gloss, 2-d vector)``."""
    from vlt.embedding.similarity import EmbeddingStore

    store = EmbeddingStore()
    for stem, gloss, vec in entries:
        store.add(stem, np.asarray(vec, np.float32), dataset="dictionary", gloss=gloss)
    return store


def _unit(degrees):
    t = np.deg2rad(degrees)
    return [np.cos(t), np.sin(t)]


def test_rank_glosses_scores_each_gloss_by_its_best_clip():
    from vlt.embedding.signseek.retrieval import rank_glosses

    store = _store(
        [
            ("HOUSE-1", "HOUSE", _unit(60)),
            ("HOUSE-2", "HOUSE", _unit(8)),  # the best HOUSE clip
            ("HOUSE-3", "HOUSE", _unit(-70)),
            ("CAT-1", "CAT", _unit(30)),
            ("DOG-1", "DOG", _unit(120)),
        ]
    )
    ranked = rank_glosses(np.asarray(_unit(0), np.float32), store, k=3)
    assert [r[0] for r in ranked] == ["HOUSE", "CAT", "DOG"]  # each gloss once
    assert ranked[0][2] == "HOUSE-2"
    assert ranked[0][1] == pytest.approx(np.cos(np.deg2rad(8)), abs=1e-6)
    assert ranked[1][2] == "CAT-1"
    assert [r[1] for r in ranked] == sorted((r[1] for r in ranked), reverse=True)


def test_rank_glosses_exclude_and_fewer_glosses_than_k():
    from vlt.embedding.signseek.retrieval import rank_glosses

    store = _store([("A-1", "A", _unit(0)), ("B-1", "B", _unit(10)), ("B-2", "B", _unit(20))])
    query = np.asarray(_unit(0), np.float32)
    assert [r[0] for r in rank_glosses(query, store, k=5)] == ["A", "B"]
    without_self = rank_glosses(query, store, k=5, exclude=["A-1"])
    assert [r[0] for r in without_self] == ["B"]
    assert rank_glosses(query, store, k=5, exclude=["A-1", "B-1", "B-2"]) == []
    with pytest.raises(ValueError, match="k must be"):
        rank_glosses(query, store, k=0)
    from vlt.embedding.similarity import EmbeddingStore

    assert rank_glosses(query, EmbeddingStore(), k=3) == []


def test_rank_glosses_exact_when_one_gloss_floods_the_top():
    """Many clips of one gloss outrank every other gloss: the search must keep widening
    until k distinct glosses are found, not stop at the first window of clips."""
    from vlt.embedding.signseek.retrieval import rank_glosses

    entries = [(f"FLOOD-{i}", "FLOOD", _unit(i / 10)) for i in range(150)]  # 0 .. 15 degrees
    entries += [("B-1", "B", _unit(40)), ("C-1", "C", _unit(60)), ("D-1", "D", _unit(80))]
    ranked = rank_glosses(np.asarray(_unit(0), np.float32), _store(entries), k=4)
    assert [r[0] for r in ranked] == ["FLOOD", "B", "C", "D"]
    assert ranked[0][2] == "FLOOD-0"


def test_rank_glosses_ignores_entries_without_gloss():
    from vlt.embedding.signseek.retrieval import rank_glosses

    store = _store([("x", None, _unit(0)), ("A-1", "A", _unit(45))])
    assert [r[0] for r in rank_glosses(np.asarray(_unit(0), np.float32), store)] == ["A"]


@pytest.fixture
def dict_dir(tmp_path):
    d = tmp_path / "dictionary"
    d.mkdir()
    for i, (name, deg) in enumerate(
        [("HOUSE-1", 0), ("HOUSE-2", 10), ("CAT-1", 90), ("DOG-1", 180)]
    ):
        _angle_clip(d / f"{name}.h5", deg, seed=i)
    return d


def test_build_dictionary_labels_and_metadata(dict_dir):
    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files

    emb = _FakeEmbedder()
    store, report = build_dictionary(find_pose_files([dict_dir]), emb)
    assert (report.embedded, report.reused, report.skipped) == (4, 0, {})
    assert sorted(store.ids()) == ["CAT-1", "DOG-1", "HOUSE-1", "HOUSE-2"]
    vec, meta = store.get("HOUSE-2")
    assert meta["gloss"] == "HOUSE" and meta["weights_sha256"] == "a" * 64
    assert meta["video_path"].endswith("HOUSE-2.h5") and meta["dataset"] == "dictionary"
    assert np.linalg.norm(vec) == pytest.approx(1.0)


def test_build_dictionary_uses_gloss_csv(dict_dir):
    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files

    store, report = build_dictionary(
        find_pose_files([dict_dir]), _FakeEmbedder(), gloss_map={"CAT-1": "FELINE"}
    )
    assert store.get("CAT-1")[1]["gloss"] == "FELINE"
    assert store.get("DOG-1")[1]["gloss"] == "DOG"
    assert report.missing_gloss == 3  # labelled from the file name


def test_build_dictionary_rejects_duplicate_stems(tmp_path):
    from vlt.embedding.signseek.retrieval import build_dictionary

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _angle_clip(tmp_path / "a" / "X-1.h5", 0)
    _angle_clip(tmp_path / "b" / "X-1_rtmpose.h5", 30)  # same stem once the suffix is dropped
    with pytest.raises(ValueError, match="share the stem 'X-1'"):
        build_dictionary(
            [tmp_path / "a" / "X-1.h5", tmp_path / "b" / "X-1_rtmpose.h5"], _FakeEmbedder()
        )


def test_build_dictionary_store_is_reused_then_invalidated(dict_dir, tmp_path):
    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files

    files = find_pose_files([dict_dir])
    store_path = tmp_path / "dict.h5"

    emb = _FakeEmbedder()
    build_dictionary(files, emb, store_path=store_path)
    assert emb.embedded == 4 and store_path.exists()

    emb2 = _FakeEmbedder()  # same weights, nothing changed: everything reused
    store, report = build_dictionary(files, emb2, store_path=store_path)
    assert (emb2.embedded, report.reused, report.embedded) == (0, 4, 0)
    assert len(store) == 4

    _angle_clip(dict_dir / "CAT-1.h5", 45, seed=9)  # one file changes (size/mtime)
    os.utime(dict_dir / "CAT-1.h5", ns=(1, 1))
    emb3 = _FakeEmbedder()
    store, report = build_dictionary(files, emb3, store_path=store_path)
    assert (emb3.embedded, report.reused) == (1, 3)
    cat = store.get("CAT-1")[0]
    np.testing.assert_allclose(cat, _unit(45), atol=1e-5)

    emb4 = _FakeEmbedder(sha="b" * 64)  # different weights: everything re-embedded
    store, report = build_dictionary(files, emb4, store_path=store_path)
    assert (emb4.embedded, report.reused) == (4, 0)
    assert store.get("CAT-1")[1]["weights_sha256"] == "b" * 64


def test_build_dictionary_store_is_not_reused_for_a_copy_in_another_folder(dict_dir, tmp_path):
    import shutil

    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files

    store_path = tmp_path / "dict.h5"
    build_dictionary(find_pose_files([dict_dir]), _FakeEmbedder(), store_path=store_path)
    copy = tmp_path / "copy"
    shutil.copytree(dict_dir, copy)  # copy2 keeps size and mtime; only the path differs
    emb = _FakeEmbedder()
    _, report = build_dictionary(find_pose_files([copy]), emb, store_path=store_path)
    assert (emb.embedded, report.reused) == (4, 0)


def test_build_dictionary_rewrites_store_without_stale_or_duplicate_entries(dict_dir, tmp_path):
    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files
    from vlt.embedding.similarity import EmbeddingStore

    store_path = tmp_path / "dict.h5"
    build_dictionary(find_pose_files([dict_dir]), _FakeEmbedder(), store_path=store_path)
    (dict_dir / "DOG-1.h5").unlink()
    for _ in range(2):  # re-running is idempotent
        store, _ = build_dictionary(
            find_pose_files([dict_dir]), _FakeEmbedder(), store_path=store_path
        )
    assert sorted(store.ids()) == ["CAT-1", "HOUSE-1", "HOUSE-2"]
    assert sorted(EmbeddingStore(store_path).ids()) == ["CAT-1", "HOUSE-1", "HOUSE-2"]
    assert not list(tmp_path.glob("*.tmp"))


def test_build_dictionary_logs_progress(dict_dir, tmp_path, caplog, monkeypatch):
    import vlt.embedding.signseek.retrieval as retrieval

    monkeypatch.setattr(retrieval, "PROGRESS_EVERY", 2)
    (dict_dir / "BROKEN-1.h5").write_bytes(b"not hdf5")
    files = retrieval.find_pose_files([dict_dir])
    with caplog.at_level(logging.INFO, logger="vlt.embedding.signseek.retrieval"):
        retrieval.build_dictionary(files, _FakeEmbedder())
        messages = [r.getMessage() for r in caplog.records]
    assert "SignSeek dictionary: 5 pose files, 0 reused from the store, 5 to embed" in messages
    assert "SignSeek: embedded 4/5 pose files (1 skipped)" in messages

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="vlt.embedding.signseek.retrieval"):
        retrieval.embed_pose_files(files, _FakeEmbedder(), chunk=2)
        messages = [r.getMessage() for r in caplog.records]
    # BROKEN-1 sorts first, so it is skipped in the first chunk
    assert messages == [
        "SignSeek: embedded 1/5 pose files (1 skipped)",
        "SignSeek: embedded 3/5 pose files (1 skipped)",
        "SignSeek: embedded 4/5 pose files (1 skipped)",
    ]


def test_build_dictionary_skips_bad_files_but_not_when_all_are_bad(dict_dir, tmp_path):
    from vlt.embedding.signseek.retrieval import build_dictionary, find_pose_files

    (dict_dir / "BROKEN-1.h5").write_bytes(b"not hdf5")
    store, report = build_dictionary(find_pose_files([dict_dir]), _FakeEmbedder())
    assert len(store) == 4
    assert [p.name for p in report.skipped] == ["BROKEN-1.h5"]

    with pytest.raises(ValueError, match="No dictionary clip could be embedded"):
        build_dictionary([dict_dir / "BROKEN-1.h5"], _FakeEmbedder())


def test_build_dictionary_reports_high_kpt_thr_files(tmp_path):
    from vlt.embedding.signseek.retrieval import build_dictionary

    write_rtmpose_h5(tmp_path / "A-1_rtmpose.h5", T=6, kpt_thr=0.5)
    write_rtmpose_h5(tmp_path / "B-1_rtmpose.h5", T=6, kpt_thr=0.3)
    _, report = build_dictionary(
        [tmp_path / "A-1_rtmpose.h5", tmp_path / "B-1_rtmpose.h5"], _FakeEmbedder()
    )
    assert [p.name for p in report.high_kpt_thr] == ["A-1_rtmpose.h5"]


def test_load_dictionary_store_checks_weights_and_dimension(dict_dir, tmp_path):
    from vlt.embedding.signseek.retrieval import (
        build_dictionary,
        find_pose_files,
        load_dictionary_store,
    )

    store_path = tmp_path / "dict.h5"
    build_dictionary(find_pose_files([dict_dir]), _FakeEmbedder(), store_path=store_path)
    assert len(load_dictionary_store(store_path, _FakeEmbedder())) == 4
    assert len(load_dictionary_store(store_path)) == 4  # no embedder: no checks
    with pytest.raises(ValueError, match="not built with these weights"):
        load_dictionary_store(store_path, _FakeEmbedder(sha="c" * 64))
    with pytest.raises(ValueError, match="not built with these weights"):
        load_dictionary_store(
            store_path, _FakeEmbedder(sha="")
        )  # unrecorded weights can't vouch for it
    capped = _FakeEmbedder()
    capped.config.max_frames = 64
    with pytest.raises(ValueError, match="max_frames=64"):
        load_dictionary_store(store_path, capped)
    half = _FakeEmbedder()
    half.config.dtype = "bf16"
    with pytest.raises(ValueError, match="dtype=bf16"):
        load_dictionary_store(store_path, half)
    wide = _FakeEmbedder()
    wide.embedding_dim = 128
    with pytest.raises(ValueError, match="dimensions"):
        load_dictionary_store(store_path, wide)
    with pytest.raises(ValueError, match="empty"):
        load_dictionary_store(tmp_path / "missing.h5")


# ---------------------------------------------------------------------------
# vlt retrieve (CLI, fake embedder)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_embedder(monkeypatch):
    import vlt.embedding

    emb = _FakeEmbedder()

    def factory(name, **kwargs):
        assert name == "signseek"
        emb.kwargs = kwargs
        return emb

    monkeypatch.setattr(vlt.embedding, "get_embedder", factory)
    return emb


def _invoke(*args):
    from vlt.cli.main import main

    try:
        runner = CliRunner(mix_stderr=False)  # click < 8.2
    except TypeError:
        runner = CliRunner()
    raw = runner.invoke(main, ["retrieve", *map(str, args)])
    err = getattr(raw, "stderr", "") or ""
    # ``output`` carries stderr as well (messages and warnings), whatever the click version
    result = SimpleNamespace(exit_code=raw.exit_code, stdout=raw.stdout, output=raw.output + err)
    return result, err


@pytest.fixture
def queries(tmp_path):
    q = tmp_path / "queries"
    q.mkdir()
    _angle_clip(q / "Q-A.h5", 8, seed=21)  # closest to HOUSE-2 (10 degrees)
    _angle_clip(q / "Q-B.h5", 100, seed=22)  # closest to CAT
    return q


def test_retrieve_ranks_glosses_per_query(fake_embedder, dict_dir, queries):
    result, _ = _invoke(queries, "-D", dict_dir, "-k", "3", "-d", "cpu", "-b", "2")
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert [Path(r["query"]).name for r in out] == ["Q-A.h5", "Q-B.h5"]
    house, cat = out
    assert [r["gloss"] for r in house["results"]] == [
        "HOUSE",
        "CAT",
        "DOG",
    ]  # HOUSE once, not twice
    assert house["results"][0]["stem"] == "HOUSE-2"  # the best of its two clips
    assert set(house["results"][0]) == {"gloss", "score", "stem"}
    assert cat["results"][0]["gloss"] == "CAT"
    assert fake_embedder.kwargs["device"] == "cpu" and fake_embedder.kwargs["batch_size"] == 2
    assert fake_embedder.kwargs["dtype"] == "fp32"  # the default


def test_retrieve_passes_dtype_to_the_embedder(fake_embedder, dict_dir, queries):
    result, _ = _invoke(queries, "-D", dict_dir, "-d", "cpu", "--dtype", "bf16")
    assert result.exit_code == 0, result.output
    assert fake_embedder.kwargs["dtype"] == "bf16"
    result, _ = _invoke(queries, "-D", dict_dir, "--dtype", "int8")
    assert result.exit_code != 0


def test_retrieve_top_k_limits_results(fake_embedder, dict_dir, queries):
    result, _ = _invoke(queries, "-D", dict_dir, "-k", "1")
    assert all(len(r["results"]) == 1 for r in json.loads(result.stdout))


def test_retrieve_excludes_the_query_itself(fake_embedder, dict_dir):
    result, _ = _invoke(dict_dir / "CAT-1.h5", "-D", dict_dir, "-k", "5")
    assert result.exit_code == 0, result.output
    results = json.loads(result.stdout)[0]["results"]
    # CAT-1 is the only CAT clip, so without itself the CAT gloss is gone
    assert [r["gloss"] for r in results] == ["HOUSE", "DOG"]
    assert "CAT-1" not in [r["stem"] for r in results]


def test_retrieve_keeps_a_different_file_with_the_query_stem(fake_embedder, dict_dir, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    shutil.copy(dict_dir / "CAT-1.h5", other / "CAT-1.h5")  # same stem, not the same file
    result, _ = _invoke(other / "CAT-1.h5", "-D", dict_dir, "-k", "1")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)[0]["results"][0]["stem"] == "CAT-1"


def test_entries_for_file_matches_resolved_paths(tmp_path):
    from vlt.embedding.signseek.retrieval import entries_for_file
    from vlt.embedding.similarity import EmbeddingStore

    store = EmbeddingStore()
    store.add("A-1", _unit(0), dataset="d", gloss="A", video_path=str(tmp_path / "x" / "A-1.h5"))
    store.add("A-2", _unit(0), dataset="d", gloss="A", video_path=None)
    assert entries_for_file(store, tmp_path / "x" / ".." / "x" / "A-1.h5") == ["A-1"]
    assert entries_for_file(store, tmp_path / "y" / "A-1.h5") == []


def test_retrieve_writes_output_file(fake_embedder, dict_dir, queries, tmp_path):
    out = tmp_path / "res.json"
    result, err = _invoke(queries, "-D", dict_dir, "-o", out)
    assert result.exit_code == 0 and result.stdout.strip() == ""
    assert len(json.loads(out.read_text())) == 2
    assert f"Output: {out}" in err


def test_retrieve_gloss_csv(fake_embedder, dict_dir, queries, tmp_path):
    csv = tmp_path / "g.csv"
    csv.write_text("stem,gloss\nHOUSE-1,HOME\nHOUSE-2,HOME\n")
    result, err = _invoke(queries, "-D", dict_dir, "--gloss-csv", csv, "-k", "2")
    first = json.loads(result.stdout)[0]["results"]
    assert first[0]["gloss"] == "HOME"  # both HOUSE clips relabelled
    assert "2 dictionary clip(s) are not in" in err  # CAT-1 and DOG-1 fall back to file names


def test_retrieve_store_roundtrip_reuse_and_invalidation(
    fake_embedder, dict_dir, queries, tmp_path
):
    store = tmp_path / "dict_embeddings.h5"
    result, err = _invoke(queries, "-D", dict_dir, "--store", store)
    assert result.exit_code == 0, result.output
    assert store.exists()
    assert fake_embedder.embedded == 4 + 2  # dictionary + queries
    first = result.stdout

    fake_embedder.embedded = 0  # second run: dictionary comes from the store
    result, err = _invoke(queries, "-D", dict_dir, "--store", store)
    assert result.stdout == first
    assert fake_embedder.embedded == 2  # only the queries
    assert "0 embedded, 4 reused" in err

    fake_embedder.embedded = 0  # the weights change: the store is invalidated
    fake_embedder.weights_sha256 = "d" * 64
    result, err = _invoke(queries, "-D", dict_dir, "--store", store)
    assert fake_embedder.embedded == 4 + 2
    assert "4 embedded, 0 reused" in err


def test_retrieve_with_saved_store_as_dictionary(fake_embedder, dict_dir, queries, tmp_path):
    store = tmp_path / "dict.h5"
    _invoke(queries, "-D", dict_dir, "--store", store)
    fake_embedder.embedded = 0
    result, _ = _invoke(queries, "-D", store, "-k", "2")
    assert result.exit_code == 0, result.output
    assert fake_embedder.embedded == 2  # no dictionary clips re-embedded
    assert json.loads(result.stdout)[0]["results"][0]["gloss"] == "HOUSE"


def test_retrieve_saved_store_from_other_weights_is_refused(
    fake_embedder, dict_dir, queries, tmp_path
):
    store = tmp_path / "dict.h5"
    _invoke(queries, "-D", dict_dir, "--store", store)
    fake_embedder.weights_sha256 = "e" * 64
    result, _ = _invoke(queries, "-D", store)
    assert result.exit_code != 0 and "not built with these weights" in result.output


def test_retrieve_store_cannot_be_mixed_with_other_dictionaries(
    fake_embedder, dict_dir, queries, tmp_path
):
    store = tmp_path / "dict.h5"
    _invoke(queries, "-D", dict_dir, "--store", store)
    result, _ = _invoke(queries, "-D", store, "-D", dict_dir)
    assert result.exit_code != 0 and "only -D" in result.output
    result, _ = _invoke(queries, "-D", store, "--store", tmp_path / "other.h5")
    assert result.exit_code != 0


def test_retrieve_skips_bad_queries_with_a_warning(fake_embedder, dict_dir, queries):
    (queries / "BAD.h5").write_bytes(b"not hdf5")
    result, err = _invoke(queries, "-D", dict_dir)
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.stdout)) == 2  # the two good queries still answered
    assert "skipping query" in err and "BAD.h5" in err


def test_retrieve_person_applies_to_queries(fake_embedder, dict_dir, tmp_path):
    q = tmp_path / "q2"
    q.mkdir()
    write_rtmpose_h5(q / "multi_rtmpose.h5", T=8, N=2)
    result, err = _invoke(q, "-D", dict_dir, "--person", "5")  # no such slot
    assert result.exit_code == 0 and json.loads(result.stdout) == []
    assert "person 5 out of range" in err
    result, _ = _invoke(q, "-D", dict_dir, "--person", "1")
    assert len(json.loads(result.stdout)) == 1


def test_retrieve_warns_about_high_kpt_thr_files(fake_embedder, dict_dir, tmp_path):
    q = tmp_path / "q3"
    q.mkdir()
    write_rtmpose_h5(q / "clip_rtmpose.h5", T=8, kpt_thr=0.5)
    result, err = _invoke(q, "-D", dict_dir)
    assert result.exit_code == 0
    assert "kpt_thr above 0.3" in err and "--kpt-thr 0.3" in err


def test_retrieve_rejects_a_video_query_with_a_pointer(fake_embedder, dict_dir, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    result, _ = _invoke(video, "-D", dict_dir)
    assert result.exit_code != 0
    assert "reads RTMPose pose files" in result.output and "vlt extract rtmpose" in result.output
    assert "vlt spot" in result.output and "Traceback" not in result.output


def test_spot_rejects_a_pose_file_with_a_pointer(tmp_path):
    from vlt.cli.main import main

    poses = tmp_path / "video_rtmpose.h5"
    write_rtmpose_h5(poses, T=8)
    segments = tmp_path / "segments.json"
    segments.write_text("[]")
    dictionary = tmp_path / "dict"
    dictionary.mkdir()
    raw = CliRunner().invoke(main, ["spot", str(poses), "-s", str(segments), "-D", str(dictionary)])
    assert raw.exit_code != 0
    assert "reads RGB video" in raw.output and "vlt retrieve" in raw.output


def test_retrieve_duplicate_dictionary_stems_is_a_clean_error(fake_embedder, tmp_path, queries):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        _angle_clip(tmp_path / sub / "X-1.h5", 0)
    result, _ = _invoke(queries, "-D", tmp_path / "a", "-D", tmp_path / "b")
    assert result.exit_code != 0 and "share the stem" in result.output
    assert "Traceback" not in result.output


def test_retrieve_maps_library_errors_to_click_exceptions(monkeypatch, dict_dir, queries):
    import vlt.embedding

    def missing_weights(*a, **k):
        raise FileNotFoundError("SignSeek weights not found. Set VLT_SIGNSEEK_DIR=/x")

    monkeypatch.setattr(vlt.embedding, "get_embedder", missing_weights)
    result, _ = _invoke(queries, "-D", dict_dir)
    assert result.exit_code == 1
    assert "VLT_SIGNSEEK_DIR" in result.output and "Traceback" not in result.output

    def no_torch(*a, **k):
        raise ImportError("No module named 'torch'")

    monkeypatch.setattr(vlt.embedding, "get_embedder", no_torch)
    result, _ = _invoke(queries, "-D", dict_dir)
    assert result.exit_code == 1 and "torch" in result.output


def test_retrieve_validates_options(fake_embedder, dict_dir, queries):
    assert _invoke(queries, "-D", dict_dir, "-k", "0")[0].exit_code != 0
    assert _invoke(queries, "-D", dict_dir, "-b", "0")[0].exit_code != 0
    assert _invoke(queries, "-D", dict_dir / "nope")[0].exit_code != 0
    result, _ = _invoke(queries)  # -D is required
    assert result.exit_code != 0


def test_retrieve_is_registered_on_the_cli():
    from vlt.cli.main import main

    assert "retrieve" in main.commands


# ---------------------------------------------------------------------------
# SignRetriever (fake embedder)
# ---------------------------------------------------------------------------


def test_retriever_from_poses_ranks_with_the_default_embedder(fake_embedder, dict_dir, queries):
    from vlt.embedding.signseek import GlossMatch, SignRetriever

    retriever = SignRetriever.from_poses([dict_dir], device="cpu", batch_size=2)
    assert len(retriever) == 4 and retriever.report.embedded == 4
    assert fake_embedder.kwargs == {"device": "cpu", "batch_size": 2}

    matches = retriever.lookup(queries / "Q-A.h5", k=3)
    assert all(isinstance(m, GlossMatch) for m in matches)
    assert [m.gloss for m in matches] == ["HOUSE", "CAT", "DOG"]
    gloss, score, stem = matches[0]  # unpacks like rank_glosses
    assert (gloss, stem) == ("HOUSE", "HOUSE-2") and score > 0.99
    assert retriever.lookup(queries / "Q-B.h5", k=1)[0].gloss == "CAT"


def test_retriever_lookup_matches_the_cli(fake_embedder, dict_dir, queries):
    from vlt.embedding.signseek import SignRetriever

    result, _ = _invoke(queries / "Q-A.h5", "-D", dict_dir, "-k", "4")
    expected = json.loads(result.stdout)[0]["results"]
    got = SignRetriever.from_poses([dict_dir]).lookup(queries / "Q-A.h5", k=4)
    assert [dict(gloss=m.gloss, score=m.score, stem=m.stem) for m in got] == expected


def test_retriever_excludes_the_query_own_file_unless_told_not_to(fake_embedder, dict_dir):
    from vlt.embedding.signseek import SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    own = dict_dir / "CAT-1.h5"
    assert "CAT" not in [m.gloss for m in retriever.lookup(own, k=5)]
    assert retriever.lookup(own, k=1, exclude_self=False)[0].stem == "CAT-1"
    # a frame range is a different clip from the dictionary's whole-file entry
    assert retriever.lookup(own, k=1, start=0, end=4)[0].stem == "CAT-1"


def test_retriever_accepts_clip_arrays_and_rejects_range_arguments(fake_embedder, dict_dir):
    from vlt.embedding.signseek import SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    kp, sc = synth_pose(10, seed=3)
    kp[:, 0, :] = 100.0 * np.array([np.cos(np.deg2rad(180)), np.sin(np.deg2rad(180))])
    assert retriever.lookup((kp, sc), k=1)[0].gloss == "DOG"
    with pytest.raises(ValueError, match="only apply to a pose H5"):
        retriever.lookup((kp, sc), start=0)


def test_retriever_lookup_many_reports_skipped_and_high_kpt_thr(fake_embedder, dict_dir, queries):
    from vlt.embedding.signseek import SignRetriever

    write_rtmpose_h5(queries / "Q-C_rtmpose.h5", T=12, kpt_thr=0.5)
    (queries / "bad.h5").write_bytes(b"not an hdf5 file")
    retriever = SignRetriever.from_poses([dict_dir])
    out = retriever.lookup_many([queries])
    assert sorted(p.name for p in out.matches) == ["Q-A.h5", "Q-B.h5", "Q-C_rtmpose.h5"]
    assert [p.name for p in out.skipped] == ["bad.h5"]
    assert [p.name for p in out.high_kpt_thr] == ["Q-C_rtmpose.h5"]
    assert out.matches[queries / "Q-A.h5"][0].gloss == "HOUSE"


def test_retriever_from_store_reuses_embeddings_and_checks_weights(
    fake_embedder, dict_dir, tmp_path
):
    from vlt.embedding.signseek import SignRetriever

    store = tmp_path / "dict.h5"
    SignRetriever.from_poses([dict_dir], store_path=store)
    first = fake_embedder.embedded
    assert SignRetriever.from_poses([dict_dir], store_path=store).report.reused == 4
    assert fake_embedder.embedded == first  # nothing re-embedded

    assert len(SignRetriever.from_store(store)) == 4
    with pytest.raises(ValueError, match="not built with these weights"):
        SignRetriever.from_store(store, _FakeEmbedder(sha="b" * 64))


def test_retriever_gloss_csv_and_argument_errors(fake_embedder, dict_dir, tmp_path):
    from vlt.embedding.signseek import SignRetriever
    from vlt.embedding.signseek.retrieval import SignRetriever as Direct

    csv_path = tmp_path / "glosses.csv"
    csv_path.write_text("stem,gloss\nCAT-1,FELINE\n")
    retriever = SignRetriever.from_poses([dict_dir], gloss_map=csv_path)
    assert retriever.store.get("CAT-1")[1]["gloss"] == "FELINE"
    assert retriever.report.missing_gloss == 3

    assert SignRetriever is Direct
    with pytest.raises(TypeError, match="cannot be combined"):
        SignRetriever.from_poses([dict_dir], _FakeEmbedder(), device="cpu")
    with pytest.raises(ValueError, match="batch_size"):
        SignRetriever.from_poses([dict_dir], batch_size=0)
    with pytest.raises(FileNotFoundError):
        SignRetriever.from_poses([dict_dir / "nope"])


# ---------------------------------------------------------------------------
# Continuous video: segments JSON, SignRetriever.gloss_segments, retrieve --segments
# ---------------------------------------------------------------------------


def _write_json(path, data):
    path.write_text(json.dumps(data))
    return path


def test_read_segments_json_single_person_and_bare_list(tmp_path):
    from vlt.segmentation import VideoSegments, read_segments_json

    doc = {
        "vid": {
            "fps": 25.0,
            "num_frames": 50,
            "start_frame_offset": 7,
            "segments": [{"start_frame": 1, "end_frame": 4}, {"start_frame": 9, "end_frame": 12}],
        }
    }
    read = read_segments_json(_write_json(tmp_path / "s.json", doc))
    assert read == VideoSegments(
        spans=[(1, 4), (9, 12)], video_key="vid", fps=25.0, num_frames=50, frame_offset=7
    )
    bare = read_segments_json(
        _write_json(tmp_path / "b.json", [{"start_frame": 3, "end_frame": 5}])
    )
    assert bare.spans == [(3, 5)] and bare.fps is None and bare.frame_offset == 0
    with pytest.raises(ValueError, match="start_frame and end_frame"):
        read_segments_json(_write_json(tmp_path / "x.json", [{"start": 3}]))


def test_read_segments_json_recovers_the_offset_of_older_files(tmp_path):
    from vlt.segmentation import read_segments_json

    # written by `vlt segment --start 100` at 25 fps before start_frame_offset was recorded
    seg = {"start_frame": 4, "end_frame": 9, "start_sec": round(104 / 25, 4)}
    doc = {"vid": {"fps": 25.0, "segments": [seg]}}
    assert read_segments_json(_write_json(tmp_path / "s.json", doc)).frame_offset == 100


def test_read_segments_json_picks_the_video_and_person(tmp_path):
    from vlt.segmentation import read_segments_json

    people = {
        "0": {"segments": [{"start_frame": 0, "end_frame": 4}]},
        "3": {"segments": [{"start_frame": 10, "end_frame": 14}]},
    }
    doc = {"a": {"fps": 25.0, "persons": people}, "b": [{"start_frame": 1, "end_frame": 2}]}
    path = _write_json(tmp_path / "s.json", doc)
    with pytest.raises(ValueError, match="several videos"):
        read_segments_json(path)
    with pytest.raises(ValueError, match="'c' not found"):
        read_segments_json(path, video_key="c")
    assert read_segments_json(path, video_key="b").spans == [(1, 2)]
    with pytest.raises(ValueError, match="several people"):
        read_segments_json(path, video_key="a")
    picked = read_segments_json(path, video_key="a", person_id=3)
    assert (picked.spans, picked.person_id) == ([(10, 14)], 3)
    assert read_segments_json(path, video_key="a", default_person_id=0).person_id == 0
    with pytest.raises(ValueError, match="Person id 7 not found"):
        read_segments_json(path, video_key="a", person_id=7)


def _continuous_video(path, fps=25.0):
    """A 60-frame SignSeek-layout video whose joint 0 points at a different angle in
    each 10-frame block (so the fake embedder sees one sign per block); the last
    block has no confident body joints."""
    kp, sc = synth_pose(60, seed=5)
    for block, degrees in enumerate([45, 8, 45, 95, 175, 45]):
        theta = np.deg2rad(degrees)
        kp[block * 10 : block * 10 + 10, 0, :] = 100.0 * np.array(
            [np.cos(theta), np.sin(theta)], np.float32
        )
    sc[50:60, BODY] = 0.0
    write_signseek_h5(path, kp=kp, sc=sc, fps=fps)
    return path


@pytest.fixture
def video_poses(tmp_path):
    return _continuous_video(tmp_path / "video.h5")


@pytest.fixture
def video_segments(tmp_path):
    """``vlt segment --start 10`` output for :func:`_continuous_video`: frames are
    relative to frame 10 of the video."""
    spans = [(0, 9), (20, 29), (30, 39), (40, 49), (60, 70), (5, 3)]
    doc = {
        "video": {
            "fps": 25.0,
            "num_frames": 50,
            "start_frame_offset": 10,
            "segments": [{"start_frame": s, "end_frame": e} for s, e in spans],
        }
    }
    return _write_json(tmp_path / "video_segments.json", doc)


def test_gloss_segments_ranks_each_segment(fake_embedder, dict_dir, video_poses, video_segments):
    from vlt.embedding.signseek import SegmentGlosses, SignRetriever, VideoGlosses
    from vlt.segmentation import read_segments_json

    retriever = SignRetriever.from_poses([dict_dir])
    glosses = retriever.gloss_segments(video_poses, read_segments_json(video_segments), k=2)
    assert isinstance(glosses, VideoGlosses)
    assert (glosses.fps, glosses.frame_offset, glosses.person) == (25.0, 10, 0)
    assert all(isinstance(seg, SegmentGlosses) for seg in glosses.segments)
    assert [(s.start_frame, s.end_frame) for s in glosses.segments] == [(0, 9), (20, 29), (30, 39)]
    assert [[m.gloss for m in s.matches] for s in glosses.segments] == [
        ["HOUSE", "CAT"],
        ["CAT", "HOUSE"],
        ["DOG", "CAT"],
    ]
    assert glosses.segments[0].matches[0].stem == "HOUSE-2"
    assert [(s, e) for s, e, _ in glosses.skipped] == [(40, 49), (60, 70), (5, 3)]
    reasons = [r for *_, r in glosses.skipped]
    assert "body keypoints" in reasons[0] and "outside" in reasons[1] and "before" in reasons[2]


def test_gloss_segments_takes_plain_spans_and_pose_clips(fake_embedder, dict_dir, video_poses):
    from vlt.embedding.signseek import PoseClips, SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    poses = PoseClips(video_poses)
    glosses = retriever.gloss_segments(poses, [(10, 19), (30, 39), (0, 1)], k=1, min_frames=5)
    assert [s.matches[0].gloss for s in glosses.segments] == ["HOUSE", "CAT"]
    assert glosses.skipped == [(0, 1, "shorter than 5 frames")]
    shifted = retriever.gloss_segments(poses, [(0, 9)], k=1, frame_offset=40)
    assert shifted.segments[0].matches[0].gloss == "DOG"  # pose frames 40-49


def test_gloss_segments_matches_lookup_of_the_same_frames(fake_embedder, dict_dir, video_poses):
    from vlt.embedding.signseek import SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    seg = retriever.gloss_segments(video_poses, [(30, 39)], k=3).segments[0]
    assert seg.matches == retriever.lookup(video_poses, k=3, start=30, end=39)


def test_gloss_segments_checks_fps_person_and_arguments(fake_embedder, dict_dir, video_poses):
    from vlt.embedding.signseek import SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    with pytest.raises(ValueError, match="30 fps .* 25 fps"):
        retriever.gloss_segments(video_poses, [(0, 9)], fps=30.0)
    with pytest.raises(ValueError, match="person 2 out of range"):
        retriever.gloss_segments(video_poses, [(0, 9)], person=2)
    with pytest.raises(ValueError, match="k must be"):
        retriever.gloss_segments(video_poses, [(0, 9)], k=0)
    with pytest.raises(ValueError, match="min_frames"):
        retriever.gloss_segments(video_poses, [(0, 9)], min_frames=0)


def test_gloss_segments_cuts_a_segment_at_the_end_of_the_file(
    fake_embedder, dict_dir, video_poses, caplog
):
    from vlt.embedding.signseek import SignRetriever

    retriever = SignRetriever.from_poses([dict_dir])
    with caplog.at_level(logging.WARNING, logger="vlt.embedding.signseek.retrieval"):
        glosses = retriever.gloss_segments(video_poses, [(40, 80)], k=2)
    assert glosses.segments[0].matches == retriever.lookup(video_poses, k=2, start=40, end=59)
    assert "ends past" in caplog.text


def test_video_glosses_to_dict_and_eaf(fake_embedder, dict_dir, video_poses, tmp_path):
    from vlt.embedding.signseek import SignRetriever
    from vlt.io.elan_roundtrip import ElanDocument

    retriever = SignRetriever.from_poses([dict_dir])
    glosses = retriever.gloss_segments(video_poses, [(0, 9), (20, 29)], k=2, frame_offset=10)
    out = glosses.to_dict()
    assert out["query"] == str(video_poses) and out["frame_offset"] == 10
    first = out["segments"][0]
    assert (first["start_frame"], first["end_frame"]) == (0, 9)
    assert (first["start_sec"], first["end_sec"]) == (0.4, 0.8)  # frames 10..19 at 25 fps
    assert [r["gloss"] for r in first["results"]] == ["HOUSE", "CAT"]
    assert json.loads(glosses.save_json(tmp_path / "g.json").read_text()) == out

    eaf = tmp_path / "video.eaf"
    doc = ElanDocument.new()
    doc.add_tier("Segments")
    doc.add_segment("Segments", 0.4, 0.8, "sign")
    doc.save(eaf)
    for _ in range(2):  # a second run replaces the tiers instead of appending
        glosses.save_eaf(eaf)
    doc = ElanDocument.open(eaf)
    assert [t.name for t in doc.get_tiers()] == ["Segments", "Gloss", "Gloss candidates"]
    best = doc.get_segments(tiers=["Gloss"])
    assert [(s.label, s.start, s.end) for s in best] == [("HOUSE", 0.4, 0.8), ("CAT", 1.2, 1.6)]
    candidates = doc.get_segments(tiers=["Gloss candidates"])
    assert candidates[0].label.startswith("HOUSE 1.00 | CAT ")

    glosses.fps = None
    with pytest.raises(ValueError, match="frame rate is unknown"):
        glosses.save_eaf(tmp_path / "other.eaf")


def test_retrieve_segments_glosses_a_continuous_video(
    fake_embedder, dict_dir, video_poses, video_segments, tmp_path
):
    eaf = tmp_path / "out.eaf"
    result, err = _invoke(
        video_poses, "-D", dict_dir, "-s", video_segments, "-k", "1", "--eaf-out", eaf
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert out["frame_offset"] == 10
    assert [s["results"][0]["gloss"] for s in out["segments"]] == ["HOUSE", "CAT", "DOG"]
    assert len(out["skipped"]) == 3
    assert "skipping segment [40, 49]" in err and "3 glossed, 3 skipped" in err

    from vlt.io.elan_roundtrip import ElanDocument

    labels = [s.label for s in ElanDocument.open(eaf).get_segments(tiers=["Gloss"])]
    assert labels == ["HOUSE", "CAT", "DOG"]


def test_retrieve_segments_person_and_option_errors(
    fake_embedder, dict_dir, video_poses, queries, tmp_path
):
    people = {
        "0": {"segments": [{"start_frame": 10, "end_frame": 19}]},
        "4": {"segments": [{"start_frame": 30, "end_frame": 39}]},
    }
    seg = _write_json(tmp_path / "multi.json", {"video": {"fps": 25.0, "persons": people}})
    result, _ = _invoke(video_poses, "-D", dict_dir, "-s", seg)
    assert result.exit_code != 0 and "--segments-person" in result.output
    result, _ = _invoke(video_poses, "-D", dict_dir, "-s", seg, "--segments-person", "4", "-k", "1")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["segments"][0]["results"][0]["gloss"] == "CAT"

    result, _ = _invoke(queries, "-D", dict_dir, "-s", seg)  # two query files
    assert result.exit_code != 0 and "exactly one QUERY" in result.output
    result, _ = _invoke(video_poses, "-D", dict_dir, "--eaf-out", tmp_path / "x.eaf")
    assert result.exit_code != 0 and "need --segments" in result.output


def test_retrieve_segments_warns_when_people_may_not_line_up(fake_embedder, dict_dir, tmp_path):
    pose = tmp_path / "two_rtmpose.h5"
    write_rtmpose_h5(pose, T=20, N=2)
    people = {"5": {"segments": [{"start_frame": 0, "end_frame": 9}]}}
    seg = _write_json(tmp_path / "s.json", {"two": {"fps": 25.0, "persons": people}})
    result, err = _invoke(pose, "-D", dict_dir, "-s", seg)
    assert result.exit_code == 0, result.output
    assert "numbers its 2 people" in err
    _, err = _invoke(pose, "-D", dict_dir, "-s", seg, "--person", "1")
    assert "numbers its" not in err
