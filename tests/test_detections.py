"""Tests for the canonical dense detection schema (vlt.io.detections)."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from vlt.io import Detection, DetectionSequence, load_detections, save_detections


def test_public_api_exports():
    # The unified API must be importable straight from vlt.io.
    assert all(
        callable(x) or isinstance(x, type)
        for x in (load_detections, save_detections, DetectionSequence, Detection)
    )


def test_v2_round_trip(tmp_path):
    T, D, K = 6, 2, 21
    valid = np.array([[1, 1], [1, 0], [0, 0], [1, 1], [1, 0], [1, 1]], dtype=bool)
    kp3 = np.random.rand(T, D, K, 3).astype(np.float32)
    kp2 = np.random.rand(T, D, K, 2).astype(np.float32)
    boxes = np.random.rand(T, D, 4).astype(np.float32)
    box_scores = np.random.rand(T, D).astype(np.float32)
    hand = np.array([[1, 0], [1, -1], [-1, -1], [1, 0], [0, -1], [1, 0]], dtype=np.int8)
    params = {
        "mano/betas": np.random.rand(T, D, 10).astype(np.float32),
        "mano/hand_pose": np.random.rand(T, D, 15, 3, 3).astype(np.float32),
    }

    p = tmp_path / "det.h5"
    save_detections(
        p,
        valid=valid,
        fps=24.0,
        extractor="wilor",
        keypoint_format="mano_21",
        keypoints_3d=kp3,
        keypoints_2d=kp2,
        boxes=boxes,
        box_scores=box_scores,
        handedness=hand,
        params=params,
        resolution=(1280, 720),
    )

    det = load_detections(p)
    assert det.num_frames == T and det.num_detections == D
    assert det.extractor == "wilor" and det.keypoint_format == "mano_21"
    assert np.array_equal(det.valid, valid)
    assert np.allclose(det.keypoints_3d, kp3)
    assert np.allclose(det.keypoints_2d, kp2)
    assert np.array_equal(det.handedness, hand)
    assert set(det.params) == {"mano/betas", "mano/hand_pose"}
    assert np.allclose(det.params["mano/hand_pose"], params["mano/hand_pose"])


def test_frame_indexing_skips_padded_slots(tmp_path):
    valid = np.array([[1, 1], [1, 0], [0, 0]], dtype=bool)
    kp3 = np.random.rand(3, 2, 5, 3).astype(np.float32)
    p = tmp_path / "d.h5"
    save_detections(p, valid=valid, fps=25.0, extractor="x", keypoints_3d=kp3)
    det = load_detections(p)
    assert len(det[0]) == 2  # two real detections
    assert len(det[1]) == 1  # one real, one padded
    assert len(det[2]) == 0  # all padded
    assert list(det.counts) == [2, 1, 0]
    # the real detection in frame 1 is slot 0
    assert det[1][0].slot == 0
    assert np.allclose(det[1][0].keypoints_3d, kp3[1, 0])


def test_to_pose_sequence_flattens_detection_axis(tmp_path):
    valid = np.ones((4, 2), bool)
    kp3 = np.random.rand(4, 2, 21, 3).astype(np.float32)
    p = tmp_path / "d.h5"
    save_detections(p, valid=valid, fps=24.0, extractor="wilor", keypoints_3d=kp3)
    ps = load_detections(p).to_pose_sequence()
    assert ps.data.shape == (4, 42, 3)  # 2 hands x 21 keypoints
    assert ps.fps == 24.0


def test_save_rejects_mismatched_shapes(tmp_path):
    valid = np.ones((3, 2), bool)
    with pytest.raises(ValueError):
        save_detections(
            tmp_path / "bad.h5",
            valid=valid,
            fps=24.0,
            extractor="x",
            keypoints_3d=np.zeros((3, 3, 5, 3), np.float32),
        )  # D mismatch (3 != 2)


def _write_legacy_img_idx(path):
    """A WiLoR-style legacy file: flat per-detection rows keyed by img_idx."""
    # frames: 0 -> 2 hands, 1 -> 1 hand, 2 -> 0 hands  (3 detections total)
    img_idx = np.array([0, 0, 1], dtype=np.int32)
    with h5py.File(path, "w") as f:
        f.create_dataset("img_idx", data=img_idx)
        f.create_dataset("kpts_3d", data=np.random.rand(3, 21, 3).astype(np.float32))
        f.create_dataset("bboxes", data=np.random.rand(3, 4).astype(np.float32))
        f.create_dataset("confidence", data=np.random.rand(3).astype(np.float32))
        f.create_dataset("right", data=np.array([True, False, True]))
        f.create_dataset("cam", data=np.random.rand(3, 3).astype(np.float32))  # extra field
        g = f.create_group("mano")
        g.create_dataset("betas", data=np.random.rand(3, 10).astype(np.float32))
        g.create_dataset("global_orient", data=np.random.rand(3, 1, 3, 3).astype(np.float32))
        g.create_dataset("hand_pose", data=np.random.rand(3, 15, 3, 3).astype(np.float32))
        f.attrs["extractor"] = "wilor"
        f.attrs["fps"] = 24.0
        f.attrs["num_frames"] = 3


def test_legacy_sweep_is_lossless(tmp_path):
    """Extra per-detection arrays (e.g. cam) must survive into params/."""
    p = tmp_path / "legacy_wilor.h5"
    _write_legacy_img_idx(p)
    det = load_detections(p)
    assert "cam" in det.params and det.params["cam"].shape == (3, 2, 3)


def test_legacy_resave_keeps_resolution(tmp_path):
    """Re-saving a legacy file as canonical must keep its resolution attr."""
    legacy = tmp_path / "legacy_wilor.h5"
    _write_legacy_img_idx(legacy)
    with h5py.File(legacy, "a") as f:
        f.attrs["resolution"] = [1080, 1920]
    canonical = tmp_path / "canonical_wilor.h5"
    load_detections(legacy).save(canonical)
    with h5py.File(canonical, "r") as f:
        assert list(f.attrs["resolution"]) == [1080, 1920]


@pytest.mark.gpu
def test_canonical_resave_round_trips_consumers(tmp_path):
    """A legacy file re-saved as canonical must read back identically AND yield
    identical segmenter features — proving consumers work on canonical output."""
    pytest.importorskip("torch")  # h5_to_features (segmenter consumer) needs torch
    from vlt.data.formats import load_poses
    from vlt.segmentation.h5_loader import h5_to_features

    legacy = tmp_path / "legacy_wilor.h5"
    _write_legacy_img_idx(legacy)

    # Re-save as canonical (the path extractor writers now take).
    canonical = tmp_path / "canonical_wilor.h5"
    load_detections(legacy).save(canonical)

    with h5py.File(canonical, "r") as f:
        assert int(f.attrs["schema_version"]) == 2

    # Segmenter feature extraction: identical on legacy and canonical.
    feat_legacy = h5_to_features(legacy)
    feat_canonical = h5_to_features(canonical)
    assert feat_legacy.shape == feat_canonical.shape == (3, 192)
    assert np.allclose(feat_legacy.numpy(), feat_canonical.numpy(), atol=1e-4)

    # WiLoR format loader (single hand): identical on legacy and canonical.
    ps_legacy = load_poses(legacy, format="wilor", fps=24.0, hand="right")
    ps_canonical = load_poses(canonical, format="wilor", fps=24.0, hand="right")
    assert np.allclose(ps_legacy.data, ps_canonical.data, atol=1e-4)


def test_legacy_img_idx_densifies(tmp_path):
    p = tmp_path / "legacy_wilor.h5"
    _write_legacy_img_idx(p)
    det = load_detections(p)
    assert det.num_frames == 3
    assert det.num_detections == 2  # max hands in any frame
    assert list(det.counts) == [2, 1, 0]
    assert det.keypoints_3d.shape == (3, 2, 21, 3)
    assert det.handedness[0, 0] == 1 and det.handedness[0, 1] == 0  # right, left
    assert "mano/betas" in det.params and det.params["mano/betas"].shape == (3, 2, 10)


def _write_legacy_frame_idx(path):
    """A TEASER/MediaPipe-style legacy file: CSR frame_idx [start, count]."""
    with h5py.File(path, "w") as f:
        f.create_dataset("frame_idx", data=np.array([[0, 1], [1, 1], [2, 1]], dtype=np.int32))
        f.create_dataset("boxes", data=np.random.rand(3, 4).astype(np.float32))
        f.create_dataset("boxes_scores", data=np.random.rand(3).astype(np.float32))
        g = f.create_group("flame")
        g.create_dataset("expression", data=np.random.rand(3, 50).astype(np.float32))
        f.attrs["extractor"] = "teaser"
        f.attrs["fps"] = 24.0
        f.attrs["num_frames"] = 3


def test_legacy_frame_idx_densifies(tmp_path):
    p = tmp_path / "legacy_teaser.h5"
    _write_legacy_frame_idx(p)
    det = load_detections(p)
    assert det.num_frames == 3 and det.num_detections == 1
    assert det.boxes.shape == (3, 1, 4)
    assert det.box_scores.shape == (3, 1)
    assert "flame/expression" in det.params
    assert det.keypoints_3d is None  # FLAME has no explicit keypoints


def _write_multiperson_teaser(path):
    """External TEASER run (save_all_bbox=True): one FLAME track per detected
    person nested under integer keys, no top-level cam/successful_frames."""
    with h5py.File(path, "w") as f:
        # Two tracks: person 0 is the signer (3 frames), person 1 a short spurious
        # track (1 frame). No top-level num_frames/fps/extractor, mirroring the
        # real BSLCP cluster files.
        for key, sf in (("0", np.array([0, 1, 2], np.int32)), ("1", np.array([2], np.int32))):
            g = f.create_group(key)
            n = len(sf)
            g.create_dataset("successful_frames", data=sf)
            g.create_dataset("boxes", data=np.random.rand(n, 4).astype(np.float16))
            g.create_dataset("boxes_scores", data=np.random.rand(n).astype(np.float16))
            g.create_dataset("cam", data=np.random.rand(n, 3).astype(np.float16))
            g.create_dataset("pose_params", data=np.random.rand(n, 3).astype(np.float16))
            fl = g.create_group("flame")
            fl.create_dataset("expression", data=np.random.rand(n, 50).astype(np.float32))
            fl.create_dataset("shape", data=np.random.rand(n, 300).astype(np.float32))


def test_multiperson_teaser_picks_signer(tmp_path):
    """save_all_bbox=True nests FLAME per person under integer keys; the loader
    must resolve the largest track (the signer) instead of failing to infer frames."""
    p = tmp_path / "BF3n.h5"
    _write_multiperson_teaser(p)
    det = load_detections(p)
    assert det.extractor == "teaser"
    assert det.keypoint_format == "flame"
    assert det.num_frames == 3 and det.num_detections == 1  # person 0's track
    assert list(det.counts) == [1, 1, 1]
    assert det.boxes.shape == (3, 1, 4)
    assert det.params["flame/expression"].shape == (3, 1, 50)
    assert "cam" in det.params and "pose_params" in det.params


def test_from_extractor_results_real_wilor_shape(tmp_path):
    """The writer path must tolerate the real WiLoR results dict: a scalar
    ``num_detections`` key and corner-format ``bboxes`` (M, 2, 2)."""
    from vlt.io.detections import DetectionSequence

    M, T = 5, 4
    results = {
        "img_idx": np.array([0, 0, 1, 2, 3], dtype=np.int32),
        "kpts_3d": np.random.rand(M, 21, 3).astype(np.float32),
        "bboxes": np.random.rand(M, 2, 2).astype(np.float32),  # corner format
        "confidence": np.random.rand(M).astype(np.float32),
        "right": np.array([1, 0, 1, 0, 1], dtype=bool),
        "cam": np.random.rand(M, 3).astype(np.float32),
        "mano": {
            "global_orient": np.random.rand(M, 1, 3, 3).astype(np.float32),
            "hand_pose": np.random.rand(M, 15, 3, 3).astype(np.float32),
            "betas": np.random.rand(M, 10).astype(np.float32),
        },
        "num_detections": M,  # scalar — must not crash the lossless sweep
    }
    det = DetectionSequence.from_extractor_results(
        results, {"extractor": "wilor", "fps": 24.0, "num_frames": T}
    )
    p = tmp_path / "w.h5"
    det.save(p)
    rt = load_detections(p)
    assert rt.num_frames == T
    assert rt.boxes.shape == (T, rt.num_detections, 4)  # (M,2,2) normalised to xyxy
    assert "cam" in rt.params  # extra per-detection array preserved
    assert "num_detections" not in rt.params  # scalar not swept


def test_save_marks_boxes_as_xyxy(tmp_path):
    p = tmp_path / "d.h5"
    save_detections(
        p, valid=np.ones((2, 1), bool), fps=25.0, extractor="nlf", boxes=np.ones((2, 1, 4))
    )
    with h5py.File(p, "r") as f:
        assert f.attrs["box_format"] == "xyxy"


def _drop_box_format(path):
    with h5py.File(path, "a") as f:
        del f.attrs["box_format"]


def test_older_nlf_boxes_are_read_as_xywh(tmp_path):
    # NLF extraction used to store the detector's [x, y, w, h] boxes unchanged.
    boxes = np.array([[[10, 20, 30, 40]], [[0, 0, 0, 0]]], dtype=np.float32)
    p = tmp_path / "old_nlf.h5"
    save_detections(p, valid=np.array([[1], [0]], bool), fps=25.0, extractor="nlf", boxes=boxes)
    _drop_box_format(p)

    det = load_detections(p)
    np.testing.assert_array_equal(det.boxes[0, 0], [10, 20, 40, 60])
    np.testing.assert_array_equal(det.boxes[1, 0], [0, 0, 0, 0])  # padding stays zero


def test_marked_nlf_and_unmarked_other_boxes_are_not_converted(tmp_path):
    boxes = np.array([[[10, 20, 30, 40]]], dtype=np.float32)
    nlf = tmp_path / "new_nlf.h5"
    save_detections(nlf, valid=np.ones((1, 1), bool), fps=25.0, extractor="nlf", boxes=boxes)
    wilor = tmp_path / "old_wilor.h5"
    save_detections(wilor, valid=np.ones((1, 1), bool), fps=25.0, extractor="wilor", boxes=boxes)
    _drop_box_format(wilor)

    np.testing.assert_array_equal(load_detections(nlf).boxes, boxes)
    np.testing.assert_array_equal(load_detections(wilor).boxes, boxes)


def test_converted_nlf_boxes_survive_a_resave(tmp_path):
    boxes = np.array([[[10, 20, 30, 40]]], dtype=np.float32)
    p = tmp_path / "old_nlf.h5"
    save_detections(p, valid=np.ones((1, 1), bool), fps=25.0, extractor="nlf", boxes=boxes)
    _drop_box_format(p)

    resaved = load_detections(p).save(tmp_path / "resaved.h5")
    np.testing.assert_array_equal(load_detections(resaved).boxes[0, 0], [10, 20, 40, 60])
