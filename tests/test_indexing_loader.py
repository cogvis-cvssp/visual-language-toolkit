"""Torch-free tests for sltk.indexing: imports, the H5 loader, and the ``sltk index``
CLI (with a stand-in detector). Kept apart from tests/test_indexing.py, which
skips without torch, so these also run in CI, where torch is not installed.

Run with:
    pytest tests/test_indexing_loader.py -v
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests._indexing_h5 import write_nlf_h5, write_wilor_h5

# ===========================================================================
# Torch-free import
# ===========================================================================


def test_import_and_list_detectors_stays_torch_free():
    """Importing sltk.indexing and listing backends must never pull torch."""
    code = (
        "import sys\n"
        "import sltk.indexing as idx\n"
        "assert idx.list_index_detectors() == ['ipn']\n"
        "assert 'torch' not in sys.modules, 'torch was imported eagerly'\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


def test_sltk_import_stays_torch_free():
    code = "import sys\nimport sltk\nassert 'torch' not in sys.modules\nprint('OK')\n"
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


# ===========================================================================
# H5 adapter (sltk.indexing.h5_loader)
# ===========================================================================


class TestH5Loader:
    def test_load_segment_basic_shapes(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf)
        write_wilor_h5(wilor)

        body, right, left = load_segment(nlf, wilor, 5, 15)
        assert body.shape == (11, 55, 3)
        assert right.shape == (11, 21, 3)
        assert left.shape == (11, 21, 3)

    def test_handedness_selects_correct_hand(self, tmp_path):
        """Slot 0 = left, slot 1 = right (sltk convention)."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf)
        kp3d, handedness, _ = write_wilor_h5(wilor)

        _, right, left = load_segment(nlf, wilor, 0, 4)
        # slot 1 (handedness==1) is right; slot 0 (handedness==0) is left.
        np.testing.assert_allclose(right, kp3d[0:5, 1])
        np.testing.assert_allclose(left, kp3d[0:5, 0])

    def test_inclusive_end_frame(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=20)
        write_wilor_h5(wilor, num_frames=20)

        body, _, _ = load_segment(nlf, wilor, 0, 0)
        assert body.shape[0] == 1  # single-frame segment [0, 0]

    def test_missing_hand_frames_are_held(self, tmp_path):
        """A frame with no detection for one hand is filled by nearest-valid-frame hold."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=10)
        kp3d, handedness, valid = write_wilor_h5(wilor, num_frames=10)
        # Drop the right-hand detection (slot 1) at frame 3.
        valid[3, 1] = False
        with h5py.File(wilor, "r+") as f:
            f["valid"][...] = valid

        _, right, _ = load_segment(nlf, wilor, 0, 9)
        # Frame 3's right hand should equal frame 2's (forward-filled).
        np.testing.assert_allclose(right[3], kp3d[2, 1])

    def test_hand_missing_for_whole_segment_is_zero_filled(self, tmp_path, caplog):
        """A one-handed sign (no left hand anywhere in range) loads with zeros + a warning."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=10)
        kp3d, _, valid = write_wilor_h5(wilor, num_frames=10)
        valid[:, 0] = False  # slot 0 = left hand, never detected
        with h5py.File(wilor, "r+") as f:
            f["valid"][...] = valid

        with caplog.at_level(logging.WARNING, logger="sltk.indexing.h5_loader"):
            _, right, left = load_segment(nlf, wilor, 2, 6)
        np.testing.assert_array_equal(left, np.zeros((5, 21, 3), dtype=np.float32))
        np.testing.assert_allclose(right, kp3d[2:7, 1])
        assert "No left hand detected in frames [2, 6]" in caplog.text

    def test_no_body_frames_raises_with_frame_range(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _, valid = write_nlf_h5(nlf, num_frames=10)
        write_wilor_h5(wilor, num_frames=10)
        valid[:] = False
        with h5py.File(nlf, "r+") as f:
            f["valid"][...] = valid

        with pytest.raises(ValueError, match=r"No valid body detections in frames \[0, 5\]"):
            load_segment(nlf, wilor, 0, 5)

    def test_nlf_file_with_no_detections_raises_a_clear_error(self, tmp_path):
        """An empty NLF extraction writes only ``valid`` (no ``keypoints_3d``), as when
        inference failed on every frame; the loader must say so, not crash."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        with h5py.File(nlf, "w") as f:
            f.create_dataset("valid", data=np.zeros((10, 1), dtype=bool))
            f.attrs.update(
                schema_version=2, extractor="nlf", fps=25.0, num_frames=10, num_detections=1
            )
        write_wilor_h5(wilor, num_frames=10)

        with pytest.raises(ValueError, match="nlf_h5 has no body detections at all"):
            load_segment(nlf, wilor, 0, 5)

    def test_video_poses_reads_each_file_once(self, tmp_path, monkeypatch):
        import sltk.io.detections as detections
        from sltk.indexing.h5_loader import VideoPoses, load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=40)
        write_wilor_h5(wilor, num_frames=40)

        calls = []
        real = detections.load_detections
        monkeypatch.setattr(
            detections, "load_detections", lambda p, *a, **k: calls.append(p) or real(p, *a, **k)
        )
        poses = VideoPoses(nlf, wilor)
        segments = [(0, 9), (10, 19), (20, 39)]
        loaded = [poses.segment(s, e) for s, e in segments]
        assert len(calls) == 2
        monkeypatch.setattr(detections, "load_detections", real)
        for (s, e), triple in zip(segments, loaded):
            for got, want in zip(triple, load_segment(nlf, wilor, s, e)):
                np.testing.assert_array_equal(got, want)

    def test_multi_person_selects_by_person_id(self, tmp_path):
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        num_frames = 10
        # Two body detections (persons 0 and 1).
        nlf_pid = np.zeros((num_frames, 2), dtype=np.int32)
        nlf_pid[:, 1] = 1
        kp_body, _ = write_nlf_h5(
            nlf, num_frames=num_frames, num_detections=2, person_id=nlf_pid, primary_person_id=1
        )

        # 4 hand detections: slots 0/1 = person 0's left/right, slots 2/3 = person 1's left/right.
        wilor_pid = np.zeros((num_frames, 4), dtype=np.int32)
        wilor_pid[:, 2] = 1
        wilor_pid[:, 3] = 1
        wilor_handedness = np.zeros((num_frames, 4), dtype=np.int8)
        wilor_handedness[:, 1] = 1
        wilor_handedness[:, 3] = 1
        kp_wilor, _, _ = write_wilor_h5(
            wilor,
            num_frames=num_frames,
            num_detections=4,
            handedness=wilor_handedness,
            person_id=wilor_pid,
        )

        body0, _, _ = load_segment(nlf, wilor, 0, 4, person_id=0)
        np.testing.assert_allclose(body0, kp_body[0:5, 0])

        body1, _, _ = load_segment(nlf, wilor, 0, 4, person_id=1)
        np.testing.assert_allclose(body1, kp_body[0:5, 1])

        # Default (no person_id) uses primary_person_id attr (1).
        body_default, _, _ = load_segment(nlf, wilor, 0, 4)
        np.testing.assert_allclose(body_default, kp_body[0:5, 1])

    def test_multi_person_without_person_id_matches_hands_to_bodies(self, tmp_path):
        """`sltk extract` output has no person_id: persons come from tracking,
        and each hand goes to the body it spatially belongs to."""
        from sltk.indexing.h5_loader import load_segment

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        num_frames = 10
        write_nlf_h5(nlf, num_frames=num_frames, num_detections=2, primary_person_id=None)
        # NLF slot 0 on the right of the frame, slot 1 on the left -> person ids 1 / 0.
        body_boxes = np.zeros((num_frames, 2, 4), dtype=np.float32)
        body_boxes[:, 0] = [200, 0, 300, 400]
        body_boxes[:, 1] = [0, 0, 100, 400]
        with h5py.File(nlf, "a") as f:
            f.create_dataset("boxes", data=body_boxes)

        # WiLoR slots 0/1 = right-hand person's left/right, slots 2/3 = left-hand person's.
        handedness = np.tile(np.array([0, 1, 0, 1], dtype=np.int8), (num_frames, 1))
        kp_wilor, _, _ = write_wilor_h5(
            wilor, num_frames=num_frames, num_detections=4, handedness=handedness
        )
        hand_boxes = np.zeros((num_frames, 4, 4), dtype=np.float32)
        hand_boxes[:, 0:2] = [240, 100, 260, 120]
        hand_boxes[:, 2:4] = [40, 100, 60, 120]
        with h5py.File(wilor, "a") as f:
            f.create_dataset("boxes", data=hand_boxes)

        _, right, left = load_segment(nlf, wilor, 0, 4, person_id=0)
        np.testing.assert_allclose(left, kp_wilor[0:5, 2])
        np.testing.assert_allclose(right, kp_wilor[0:5, 3])

        _, right, left = load_segment(nlf, wilor, 0, 4, person_id=1)
        np.testing.assert_allclose(left, kp_wilor[0:5, 0])
        np.testing.assert_allclose(right, kp_wilor[0:5, 1])

    def test_resolve_segment_frames_tuples_passthrough(self):
        from sltk.indexing.h5_loader import resolve_segment_frames

        assert resolve_segment_frames([(1, 5), (10, 20)]) == [(1, 5), (10, 20)]

    def test_resolve_segment_frames_requires_nlf_h5_for_time_based(self):
        from sltk.indexing.h5_loader import resolve_segment_frames

        class FakeSeg:
            start = 0.5
            end = 1.5

        with pytest.raises(ValueError, match="nlf_h5 or fps"):
            resolve_segment_frames([FakeSeg()])

    def test_frames_from_seconds(self):
        from sltk.indexing.h5_loader import frames_from_seconds

        assert frames_from_seconds(0.0, 1.0, fps=25.0) == (0, 24)
        assert frames_from_seconds(1.0, 1.0, fps=25.0) == (25, 25)  # clamped, zero-length


# ===========================================================================
# CLI (sltk index) -- with a stand-in detector, so no torch or weights
# ===========================================================================


@dataclass(frozen=True)
class _FakePrediction:
    label: str
    probability: float
    threshold: float = 0.5

    @property
    def is_index(self) -> bool:
        return self.label == "index"


class _FakeDetector:
    """Labels a segment "index" when its body's first coordinate is positive."""

    def __init__(self):
        self.batches = []

    def predict_batch(self, segments, batch_size=1, threshold=None):
        segments = list(segments)
        self.batches.append(segments)
        return [
            _FakePrediction("index" if body[0, 0, 0] > 0 else "lexical", 0.9)
            for body, _, _ in segments
        ]


@pytest.fixture
def fake_detector(monkeypatch):
    import sltk.indexing

    det = _FakeDetector()
    monkeypatch.setattr(sltk.indexing, "get_index_detector", lambda **_: det)
    return det


def _multi_person_h5(tmp_path, num_frames=20, primary_person_id=1):
    """Two signers: person 0 in detection slot 0, person 1 in slot 1 (both files)."""
    nlf = tmp_path / "v_nlf.h5"
    wilor = tmp_path / "v_wilor.h5"
    nlf_pid = np.tile(np.array([0, 1], dtype=np.int32), (num_frames, 1))
    kp_body, _ = write_nlf_h5(
        nlf,
        num_frames=num_frames,
        num_detections=2,
        person_id=nlf_pid,
        primary_person_id=primary_person_id,
    )
    wilor_pid = np.tile(np.array([0, 0, 1, 1], dtype=np.int32), (num_frames, 1))
    handedness = np.tile(np.array([0, 1, 0, 1], dtype=np.int8), (num_frames, 1))
    write_wilor_h5(
        wilor,
        num_frames=num_frames,
        num_detections=4,
        handedness=handedness,
        person_id=wilor_pid,
    )
    return nlf, wilor, kp_body


def _multi_person_json(path):
    path.write_text(
        json.dumps(
            {
                "v": {
                    "fps": 25.0,
                    "num_frames": 20,
                    "persons": {
                        "0": {"segments": [{"start_frame": 0, "end_frame": 4}]},
                        "1": {"segments": [{"start_frame": 10, "end_frame": 14}]},
                    },
                }
            }
        )
    )
    return path


class TestIndexCLI:
    def _run(self, *args):
        from click.testing import CliRunner

        from sltk.cli.commands.index import index

        return CliRunner().invoke(index, [str(a) for a in args])

    def test_requires_exactly_one_of_segments_or_eaf(self, tmp_path):
        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf)
        write_wilor_h5(wilor)

        result = self._run(nlf, wilor, "-l", "bsl")
        assert result.exit_code != 0
        assert "exactly one" in result.output

    def test_person_id_picks_segments_and_poses_together(self, tmp_path, fake_detector):
        nlf, wilor, kp_body = _multi_person_h5(tmp_path, primary_person_id=1)
        seg_json = _multi_person_json(tmp_path / "segments.json")
        out = tmp_path / "out.json"

        # Default: the NLF file's primary signer (1) for both segments and poses.
        result = self._run(nlf, wilor, "-s", seg_json, "-l", "bsl", "-o", out)
        assert result.exit_code == 0, result.output
        assert [(r["start_frame"], r["end_frame"]) for r in json.loads(out.read_text())] == [
            (10, 14)
        ]
        np.testing.assert_allclose(fake_detector.batches[-1][0][0], kp_body[10:15, 1])

        # Explicit --person-id 0 switches both.
        result = self._run(nlf, wilor, "-s", seg_json, "-l", "bsl", "-o", out, "--person-id", 0)
        assert result.exit_code == 0, result.output
        assert [(r["start_frame"], r["end_frame"]) for r in json.loads(out.read_text())] == [(0, 4)]
        np.testing.assert_allclose(fake_detector.batches[-1][0][0], kp_body[0:5, 0])

    def test_unknown_person_id_errors(self, tmp_path, fake_detector):
        nlf, wilor, _ = _multi_person_h5(tmp_path)
        seg_json = _multi_person_json(tmp_path / "segments.json")

        result = self._run(nlf, wilor, "-s", seg_json, "-l", "bsl", "--person-id", 7)
        assert result.exit_code != 0
        assert "--person-id 7 not found" in result.output

    def test_segment_without_body_is_skipped(self, tmp_path, fake_detector):
        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        _, valid = write_nlf_h5(nlf, num_frames=30)
        write_wilor_h5(wilor, num_frames=30)
        valid[10:20] = False
        with h5py.File(nlf, "r+") as f:
            f["valid"][...] = valid
        seg_json = tmp_path / "segments.json"
        seg_json.write_text(
            json.dumps(
                [
                    {"start_frame": 0, "end_frame": 9},
                    {"start_frame": 10, "end_frame": 19},
                    {"start_frame": 20, "end_frame": 29},
                ]
            )
        )
        out = tmp_path / "out.json"

        result = self._run(nlf, wilor, "-s", seg_json, "-l", "bsl", "-o", out)
        assert result.exit_code == 0, result.output
        assert "skipping segment [10, 19]" in result.output
        assert [(r["start_frame"], r["end_frame"]) for r in json.loads(out.read_text())] == [
            (0, 9),
            (20, 29),
        ]

    def test_eaf_out_rerun_replaces_index_tier(self, tmp_path, fake_detector):
        from sltk.io.elan_roundtrip import ElanDocument

        nlf = tmp_path / "v_nlf.h5"
        wilor = tmp_path / "v_wilor.h5"
        write_nlf_h5(nlf, num_frames=40)
        write_wilor_h5(wilor, num_frames=40)
        seg_json = tmp_path / "segments.json"
        seg_json.write_text(
            json.dumps([{"start_frame": 0, "end_frame": 9}, {"start_frame": 20, "end_frame": 29}])
        )
        eaf = tmp_path / "v.eaf"

        for _ in range(2):
            result = self._run(
                nlf, wilor, "-s", seg_json, "-l", "bsl", "-o", tmp_path / "o.json", "--eaf-out", eaf
            )
            assert result.exit_code == 0, result.output

        doc = ElanDocument.open(eaf)
        assert [t.name for t in doc.get_tiers()].count("Index") == 1
        segs = doc.get_segments(tiers=["Index"])
        assert [(s.start, s.end) for s in segs] == [(0.0, 0.4), (0.8, 1.2)]
