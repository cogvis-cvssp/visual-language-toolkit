"""Regression tests for multi-modal frame alignment in the SMPLFX pipeline.

These cover the bug where NLF body params were stored per-detection (sparse)
but read back as if per-frame (dense), silently desyncing body features from
the hands/face whenever NLF dropped a frame (no person) or doubled one
(multiple persons).  See ``load_nlf_for_fitting`` and the frame-count
reconciliation in ``SMPLFXFitter.fit``.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sltk.extraction.base import decode_video_frames, read_video_frames  # noqa: E402
from sltk.extraction.smplfx_deps.h5_adapters import (  # noqa: E402
    load_nlf_for_fitting,
    summarize_nlf_persons,
)
from sltk.extraction.smplfx_fitting import _clip_first_dim  # noqa: E402


def _write_nlf_h5(
    path: Path,
    img_idx: list[int],
    num_frames: int,
    boxes: list | None = None,
    marker: list[float] | None = None,
) -> None:
    """Write a minimal sparse (per-detection) NLF H5 like the NLF processor.

    ``betas`` is filled with ``marker`` (default: the source frame index) so a
    densified row can be traced back to the detection it came from.
    """
    n = len(img_idx)
    if marker is None:
        marker = list(img_idx)
    betas = (
        np.stack([np.full(10, float(m), dtype=np.float32) for m in marker])
        if n
        else np.zeros((0, 10), dtype=np.float32)
    )
    with h5py.File(path, "w") as f:
        grp = f.create_group("smplx")
        grp.create_dataset("betas", data=betas)
        grp.create_dataset("body_pose", data=np.zeros((n, 63), dtype=np.float32))
        grp.create_dataset("global_orient", data=np.zeros((n, 3), dtype=np.float32))
        grp.create_dataset("trans", data=np.zeros((n, 3), dtype=np.float32))
        grp.create_dataset("jaw_pose", data=np.zeros((n, 3), dtype=np.float32))
        f.create_dataset("img_idx", data=np.asarray(img_idx, dtype=np.int32))
        if boxes is not None:
            f.create_dataset("boxes", data=np.asarray(boxes, dtype=np.float32))
        f.attrs["num_frames"] = num_frames


class TestNLFDensification:
    """``load_nlf_for_fitting`` must scatter per-detection rows to per-frame."""

    def test_zero_detection_frame_is_filled_and_flagged(self, tmp_path: Path) -> None:
        # Frame 2 of 5 has no person detection.
        _write_nlf_h5(tmp_path / "nlf.h5", img_idx=[0, 1, 3, 4], num_frames=5)
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis")

        assert res.num_frames == 5
        betas = res.data["smplx"]["betas"].numpy()
        assert betas.shape == (5, 10)
        # Detected frames keep their own value (betas encodes the frame index).
        assert betas[0, 0] == 0
        assert betas[1, 0] == 1
        assert betas[3, 0] == 3
        assert betas[4, 0] == 4
        # The gap is filled from the nearest valid neighbour (frame 1)...
        assert betas[2, 0] == 1
        # ...but the success mask records that it was not a real detection.
        assert list(res.data["nlf_success"]) == [True, True, False, True, True]

    def test_body_pose_is_dense_per_frame(self, tmp_path: Path) -> None:
        _write_nlf_h5(tmp_path / "nlf.h5", img_idx=[0, 1, 3, 4], num_frames=5)
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis")
        # The core fix: body_pose has one row per video frame, not per detection.
        assert res.data["smplx"]["body_pose"].shape[0] == 5
        assert res.data["frame_idx"].tolist() == [0, 1, 2, 3, 4]

    def test_multiple_detections_prefers_largest_box(self, tmp_path: Path) -> None:
        # Frame 1 has two detections; the larger box (the signer) must win.
        img_idx = [0, 1, 1, 2]
        boxes = [
            [0, 0, 5, 5],  # det 0 (frame 0)
            [0, 0, 1, 1],  # det 1 (frame 1) - small
            [0, 0, 10, 10],  # det 2 (frame 1) - large -> should be chosen
            [0, 0, 5, 5],  # det 3 (frame 2)
        ]
        _write_nlf_h5(
            tmp_path / "nlf.h5",
            img_idx=img_idx,
            num_frames=3,
            boxes=boxes,
            marker=[0, 1, 2, 3],  # betas encodes the *detection* index
        )
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis")
        betas = res.data["smplx"]["betas"].numpy()
        assert res.num_frames == 3
        assert betas[0, 0] == 0
        assert betas[1, 0] == 2  # picked det 2 (largest bbox), not det 1
        assert betas[2, 0] == 3
        assert list(res.data["nlf_success"]) == [True, True, True]

    def test_trailing_missing_frames_padded(self, tmp_path: Path) -> None:
        # Detections only for frames 0-2 but the video has 5 frames.
        _write_nlf_h5(tmp_path / "nlf.h5", img_idx=[0, 1, 2], num_frames=5)
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis")
        betas = res.data["smplx"]["betas"].numpy()
        assert res.num_frames == 5
        # Trailing gaps fill from the last valid frame (2).
        assert betas[3, 0] == 2
        assert betas[4, 0] == 2
        assert list(res.data["nlf_success"]) == [True, True, True, False, False]

    def test_no_detections_yields_neutral_dense_arrays(self, tmp_path: Path) -> None:
        _write_nlf_h5(tmp_path / "nlf.h5", img_idx=[], num_frames=4)
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis")
        assert res.num_frames == 4
        betas = res.data["smplx"]["betas"].numpy()
        assert betas.shape == (4, 10)
        assert np.all(betas == 0)
        assert res.data["smplx"]["body_pose"].shape == (4, 63)
        assert not np.any(res.data["nlf_success"])

    def test_num_frames_falls_back_to_max_img_idx(self, tmp_path: Path) -> None:
        # No num_frames attr -> infer from the highest detection frame index.
        path = tmp_path / "nlf.h5"
        _write_nlf_h5(path, img_idx=[0, 1, 2], num_frames=0)
        with h5py.File(path, "a") as f:
            del f.attrs["num_frames"]
        res = load_nlf_for_fitting(path, angle_format="axis")
        assert res.num_frames == 3


class TestNLFPersonSelection:
    """NLF supports choosing which detected person becomes the fitted body."""

    def _two_person_h5(self, path: Path, num_frames: int = 4) -> None:
        # Person A: big box (area 20000), lower conf, stationary on the left.
        # Person B: small box (area 800), higher conf, stationary on the right.
        # betas encodes identity: A -> 0, B -> 1 (interleaved per detection).
        img_idx: list[int] = []
        boxes: list = []
        for fr in range(num_frames):
            img_idx += [fr, fr]
            boxes += [
                [0, 0, 100, 200, 0.80],  # A (big, low conf)
                [150, 0, 170, 40, 0.95],  # B (small, high conf)
            ]
        _write_nlf_h5(
            path,
            img_idx=img_idx,
            num_frames=num_frames,
            boxes=boxes,
            marker=[0, 1] * num_frames,
        )

    def test_largest_selects_big_person(self, tmp_path: Path) -> None:
        self._two_person_h5(tmp_path / "nlf.h5")
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis", person="largest")
        assert np.all(res.data["smplx"]["betas"].numpy()[:, 0] == 0)  # A

    def test_confidence_selects_high_conf_person(self, tmp_path: Path) -> None:
        self._two_person_h5(tmp_path / "nlf.h5")
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis", person="confidence")
        assert np.all(res.data["smplx"]["betas"].numpy()[:, 0] == 1)  # B

    def test_person_index_selects_tracked_person(self, tmp_path: Path) -> None:
        self._two_person_h5(tmp_path / "nlf.h5")
        res0 = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis", person=0)
        res1 = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis", person=1)
        # Track 0 is the largest (A); track 1 is the smaller (B).
        assert np.all(res0.data["smplx"]["betas"].numpy()[:, 0] == 0)
        assert np.all(res1.data["smplx"]["betas"].numpy()[:, 0] == 1)

    def test_out_of_range_index_falls_back_to_largest(self, tmp_path: Path) -> None:
        self._two_person_h5(tmp_path / "nlf.h5")
        res = load_nlf_for_fitting(tmp_path / "nlf.h5", angle_format="axis", person=9)
        assert np.all(res.data["smplx"]["betas"].numpy()[:, 0] == 0)  # fell back to A

    def test_summarize_lists_persons_largest_first(self, tmp_path: Path) -> None:
        self._two_person_h5(tmp_path / "nlf.h5", num_frames=5)
        people = summarize_nlf_persons(tmp_path / "nlf.h5")
        assert len(people) == 2
        assert people[0]["median_area"] > people[1]["median_area"]
        assert people[0]["coverage"] == 1.0
        assert people[1]["coverage"] == 1.0
        # A is left of B.
        assert people[0]["centroid"][0] < people[1]["centroid"][0]


class TestClipFirstDim:
    """Frame-count reconciliation clips every modality to a common length."""

    def test_clips_torch_tensor(self) -> None:
        t = torch.arange(10).reshape(5, 2)
        assert _clip_first_dim(t, 3).shape[0] == 3
        assert _clip_first_dim(t, 5).shape[0] == 5  # no-op when already == n
        assert _clip_first_dim(t, 9).shape[0] == 5  # never grows

    def test_clips_numpy_array(self) -> None:
        a = np.arange(10).reshape(5, 2)
        assert _clip_first_dim(a, 3).shape[0] == 3

    def test_clips_bool_mask(self) -> None:
        b = np.array([True, False, True, True])
        clipped = _clip_first_dim(b, 2)
        assert len(clipped) == 2
        assert clipped.dtype == bool


class TestDecodeVideoFrames:
    """The shared decoder must report the real decoded frame count."""

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            decode_video_frames(tmp_path / "does_not_exist.mp4")

    def test_decodes_synthetic_video(self, tmp_path: Path) -> None:
        cv2 = pytest.importorskip("cv2")
        path = tmp_path / "v.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
        if not writer.isOpened():
            pytest.skip("no usable mp4 writer in this environment")
        for i in range(7):
            writer.write(np.full((32, 32, 3), (i * 30) % 255, dtype=np.uint8))
        writer.release()
        if not path.exists() or path.stat().st_size == 0:
            pytest.skip("synthetic video could not be written")

        frames = decode_video_frames(path)
        assert frames.ndim == 4
        assert frames.shape[1:] == (32, 32, 3)
        assert frames.dtype == np.uint8
        assert frames.shape[0] >= 1
        # decord and the OpenCV fallback must agree on the frame count so the
        # cross-modality indices stay aligned.
        assert frames.shape[0] == read_video_frames(path).shape[0]
