"""Tests for vlt.tracking.person_tracker."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from vlt.tracking.person_tracker import (
    PersonTrack,
    PersonTrackingResult,
    _find_person_for_hand,
    match_wilor_hands,
    track_persons,
    write_person_ids,
)


def _make_nlf_det(T: int, D: int, valid: np.ndarray | None = None, **kwargs):
    """Build a mock DetectionSequence for NLF."""
    det = MagicMock()
    det.valid = valid if valid is not None else np.ones((T, D), dtype=bool)
    det.num_frames = T
    det.num_detections = D
    det.attrs = {}
    det.boxes = kwargs.get("boxes", None)
    det.keypoints_2d = kwargs.get("keypoints_2d", None)
    det.keypoints_3d = kwargs.get("keypoints_3d", None)
    return det


def _make_wilor_det(T: int, D: int, valid: np.ndarray | None = None, **kwargs):
    det = MagicMock()
    det.valid = valid if valid is not None else np.ones((T, D), dtype=bool)
    det.num_frames = T
    det.num_detections = D
    det.boxes = kwargs.get("boxes", None)
    det.handedness = kwargs.get("handedness", None)
    return det


# ---------------------------------------------------------------------------
# PersonTrackingResult helpers
# ---------------------------------------------------------------------------


class TestPersonTrackingResult:
    def test_num_persons(self):
        tracks = [PersonTrack(0, 0, 100.0, 200.0, 1.0), PersonTrack(1, 1, 300.0, 200.0, 1.0)]
        result = PersonTrackingResult(
            tracks=tracks, primary_person_id=0, slot_to_id=np.array([0, 1])
        )
        assert result.num_persons == 2

    def test_active_slots(self):
        tracks = [PersonTrack(0, 2, 100.0, 200.0, 1.0), PersonTrack(1, 5, 300.0, 200.0, 1.0)]
        result = PersonTrackingResult(
            tracks=tracks, primary_person_id=None, slot_to_id=np.array([])
        )
        assert result.active_slots == [2, 5]

    def test_primary_slot_when_set(self):
        tracks = [PersonTrack(0, 3, 100.0, 200.0, 1.0, is_primary=True)]
        result = PersonTrackingResult(
            tracks=tracks, primary_person_id=0, slot_to_id=np.array([0, -1, -1, 0])
        )
        assert result.primary_slot == 3

    def test_primary_slot_when_none(self):
        result = PersonTrackingResult(tracks=[], primary_person_id=None, slot_to_id=np.array([]))
        assert result.primary_slot is None


# ---------------------------------------------------------------------------
# track_persons
# ---------------------------------------------------------------------------


class TestTrackPersons:
    def test_single_person(self):
        T, D = 10, 2
        valid = np.zeros((T, D), dtype=bool)
        valid[:, 0] = True  # slot 0 always active
        boxes = np.zeros((T, D, 4), dtype=float)
        boxes[:, 0] = [100, 200, 200, 400]  # x1,y1,x2,y2

        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        result = track_persons(det, frame_width=640, frame_height=480)

        assert result.num_persons == 1
        assert result.tracks[0].person_id == 0
        assert result.tracks[0].slot_idx == 0

    def test_two_persons_left_right_order(self):
        T, D = 10, 2
        valid = np.ones((T, D), dtype=bool)
        boxes = np.zeros((T, D, 4), dtype=float)
        boxes[:, 0] = [400, 100, 500, 300]  # right side
        boxes[:, 1] = [50, 100, 150, 300]  # left side

        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        result = track_persons(det, frame_width=640, frame_height=480)

        assert result.num_persons == 2
        # slot 1 (x≈100) should be person_id 0 (leftmost)
        assert result.tracks[0].slot_idx == 1
        assert result.tracks[1].slot_idx == 0

    def test_no_detections_returns_empty(self):
        T, D = 10, 3
        valid = np.zeros((T, D), dtype=bool)
        det = _make_nlf_det(T, D, valid=valid)
        result = track_persons(det)

        assert result.num_persons == 0
        assert result.primary_person_id is None
        assert (result.slot_to_id == -1).all()

    def test_presence_threshold_filters_noise(self):
        T, D = 100, 2
        valid = np.zeros((T, D), dtype=bool)
        valid[:, 0] = True  # slot 0: always present
        valid[:2, 1] = True  # slot 1: only 2% of frames → filtered
        boxes = np.zeros((T, D, 4), dtype=float)
        boxes[:, 0] = [100, 100, 200, 300]

        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        result = track_persons(det, frame_width=640, frame_height=480)

        assert result.num_persons == 1
        assert result.slot_to_id[1] == -1

    def test_primary_selected_nearest_centre(self):
        T, D = 10, 2
        valid = np.ones((T, D), dtype=bool)
        boxes = np.zeros((T, D, 4), dtype=float)
        # slot 0 near left edge, slot 1 near centre
        boxes[:, 0] = [10, 200, 110, 400]
        boxes[:, 1] = [290, 200, 390, 400]  # centre≈340 → close to 320

        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        result = track_persons(det, frame_width=640, frame_height=480, select_primary=True)

        assert result.primary_person_id is not None
        primary_track = next(t for t in result.tracks if t.is_primary)
        # slot 1 has centroid at ~340, frame centre at 320 → should be primary
        assert primary_track.slot_idx == 1

    def test_no_primary_when_select_primary_false(self):
        T, D = 5, 1
        valid = np.ones((T, D), dtype=bool)
        boxes = np.zeros((T, D, 4), dtype=float)
        boxes[:, 0] = [100, 100, 200, 200]
        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        result = track_persons(det, frame_width=640, frame_height=480, select_primary=False)
        assert result.primary_person_id is None

    def test_resolution_from_attrs(self):
        T, D = 5, 1
        valid = np.ones((T, D), dtype=bool)
        boxes = np.zeros((T, D, 4), dtype=float)
        boxes[:, 0] = [300, 200, 400, 400]
        det = _make_nlf_det(T, D, valid=valid, boxes=boxes)
        det.attrs = {"resolution": [480, 640]}
        result = track_persons(det)  # no explicit frame_width/height
        assert result.num_persons == 1

    def test_keypoints_2d_centroid(self):
        T, D = 5, 1
        valid = np.ones((T, D), dtype=bool)
        kp2d = np.zeros((T, D, 55, 2), dtype=float)
        kp2d[:, 0, :, 0] = 200.0  # x
        kp2d[:, 0, :, 1] = 150.0  # y
        det = _make_nlf_det(T, D, valid=valid, keypoints_2d=kp2d)
        result = track_persons(det, frame_width=640, frame_height=480)
        assert result.num_persons == 1
        assert result.tracks[0].avg_x_center == pytest.approx(200.0)

    def test_keypoints_3d_centroid(self):
        T, D = 5, 1
        valid = np.ones((T, D), dtype=bool)
        kp3d = np.zeros((T, D, 55, 3), dtype=float)
        kp3d[:, 0, :, 0] = 100.0
        det = _make_nlf_det(T, D, valid=valid, keypoints_3d=kp3d)
        result = track_persons(det, frame_width=640, frame_height=480)
        assert result.num_persons == 1
        assert result.tracks[0].avg_x_center == pytest.approx(100.0)

    def test_no_spatial_data_uses_slot_index(self):
        T, D = 5, 2
        valid = np.ones((T, D), dtype=bool)
        det = _make_nlf_det(T, D, valid=valid)  # no boxes, no keypoints
        result = track_persons(det)
        assert result.num_persons == 2


# ---------------------------------------------------------------------------
# _find_person_for_hand
# ---------------------------------------------------------------------------


class TestFindPersonForHand:
    def test_kp2d_left_hand_match(self):
        # Build a keypoint array where slot 0 has left-hand kpts near (100,100)
        kp2d = np.zeros((2, 55, 2), dtype=float)
        kp2d[0, 20:37, :] = 100.0  # left hand joints at (100,100)

        hand_box = np.array([90.0, 90.0, 110.0, 110.0])
        slot = _find_person_for_hand(
            hand_box=hand_box,
            hand_side=0,  # left
            kp2d_frame=kp2d,
            body_boxes_frame=None,
            active_slots=[0, 1],
        )
        assert slot == 0

    def test_kp2d_no_match(self):
        kp2d = np.zeros((2, 55, 2), dtype=float)
        kp2d[0, 20:37, :] = 500.0  # far away

        hand_box = np.array([90.0, 90.0, 110.0, 110.0])
        slot = _find_person_for_hand(
            hand_box=hand_box,
            hand_side=0,
            kp2d_frame=kp2d,
            body_boxes_frame=None,
            active_slots=[0, 1],
        )
        assert slot is None

    def test_body_bbox_fallback(self):
        body_boxes = np.zeros((2, 4), dtype=float)
        body_boxes[1] = [80.0, 80.0, 120.0, 120.0]

        hand_box = np.array([95.0, 95.0, 105.0, 105.0])
        slot = _find_person_for_hand(
            hand_box=hand_box,
            hand_side=0,
            kp2d_frame=None,
            body_boxes_frame=body_boxes,
            active_slots=[0, 1],
        )
        assert slot == 1

    def test_overlap_goes_to_nearest_person_not_leftmost(self):
        # Both people's padded hand regions contain the hand; person 1's is nearer.
        kp2d = np.zeros((2, 55, 2), dtype=float)
        kp2d[0, 20:37, :] = [[60.0, 100.0], [100.0, 100.0]] * 8 + [[80.0, 100.0]]
        kp2d[1, 20:37, :] = [[95.0, 100.0], [135.0, 100.0]] * 8 + [[115.0, 100.0]]
        hand_box = np.array([108.0, 95.0, 118.0, 105.0])  # centre (113, 100)
        for order in ([0, 1], [1, 0]):
            slot = _find_person_for_hand(
                hand_box=hand_box,
                hand_side=0,
                kp2d_frame=kp2d,
                body_boxes_frame=None,
                active_slots=order,
            )
            assert slot == 1

    def test_body_bbox_overlap_goes_to_nearest_person(self):
        body_boxes = np.array([[300.0, 100.0, 500.0, 500.0], [420.0, 100.0, 620.0, 500.0]])
        hand_box = np.array([475.0, 295.0, 485.0, 305.0])  # inside both, nearer person 1
        slot = _find_person_for_hand(
            hand_box=hand_box,
            hand_side=1,
            kp2d_frame=None,
            body_boxes_frame=body_boxes,
            active_slots=[0, 1],
        )
        assert slot == 1

    def test_no_spatial_returns_none(self):
        hand_box = np.array([95.0, 95.0, 105.0, 105.0])
        slot = _find_person_for_hand(
            hand_box=hand_box,
            hand_side=0,
            kp2d_frame=None,
            body_boxes_frame=None,
            active_slots=[0],
        )
        assert slot is None


# ---------------------------------------------------------------------------
# match_wilor_hands
# ---------------------------------------------------------------------------


class TestMatchWilorHands:
    def test_returns_minus_one_when_no_wilor_boxes(self):
        wilor = _make_wilor_det(5, 2)
        wilor.boxes = None
        nlf = _make_nlf_det(5, 1)
        tracking = PersonTrackingResult([], None, np.array([-1]))
        result = match_wilor_hands(wilor, nlf, tracking)
        assert (result == -1).all()
        assert result.shape == (5, 2)

    def test_returns_minus_one_when_no_handedness(self):
        wilor = _make_wilor_det(5, 2)
        wilor.boxes = np.zeros((5, 2, 4))
        wilor.handedness = None
        nlf = _make_nlf_det(5, 1)
        tracking = PersonTrackingResult([], None, np.array([-1]))
        result = match_wilor_hands(wilor, nlf, tracking)
        assert (result == -1).all()

    def test_assigns_person_id_via_body_bbox(self):
        T, D_w, D_n = 5, 1, 1
        wilor_boxes = np.zeros((T, D_w, 4), dtype=float)
        wilor_boxes[:, 0] = [90.0, 90.0, 110.0, 110.0]
        wilor_valid = np.ones((T, D_w), dtype=bool)
        wilor_handedness = np.zeros((T, D_w), dtype=int)  # left hand

        nlf_boxes = np.zeros((T, D_n, 4), dtype=float)
        nlf_boxes[:, 0] = [70.0, 70.0, 130.0, 130.0]
        nlf_valid = np.ones((T, D_n), dtype=bool)

        wilor = _make_wilor_det(
            T, D_w, valid=wilor_valid, boxes=wilor_boxes, handedness=wilor_handedness
        )
        nlf = _make_nlf_det(T, D_n, valid=nlf_valid, boxes=nlf_boxes)
        nlf.keypoints_2d = None

        track = PersonTrack(0, 0, 100.0, 100.0, 1.0)
        slot_to_id = np.array([0], dtype=np.int32)
        tracking = PersonTrackingResult(tracks=[track], primary_person_id=0, slot_to_id=slot_to_id)

        result = match_wilor_hands(wilor, nlf, tracking)
        assert result.shape == (T, D_w)
        assert (result[:, 0] == 0).all()


# ---------------------------------------------------------------------------
# write_person_ids
# ---------------------------------------------------------------------------


class TestWritePersonIds:
    def test_writes_and_reads_back(self, tmp_path):
        import h5py

        h5_path = tmp_path / "test.h5"
        T, D = 10, 2
        arr = np.arange(T * D, dtype=np.int32).reshape(T, D)

        # Create a minimal H5 file first
        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("dummy", data=np.zeros(1))

        write_person_ids(h5_path, arr, primary_person_id=1)

        with h5py.File(str(h5_path), "r") as f:
            stored = f["person_id"][:]
            primary = f.attrs.get("primary_person_id")

        np.testing.assert_array_equal(stored, arr)
        assert primary == 1

    def test_overwrites_existing(self, tmp_path):
        import h5py

        h5_path = tmp_path / "test.h5"
        arr1 = np.zeros((5, 2), dtype=np.int32)
        arr2 = np.ones((5, 2), dtype=np.int32)

        with h5py.File(str(h5_path), "w") as f:
            f.create_dataset("dummy", data=np.zeros(1))

        write_person_ids(h5_path, arr1)
        write_person_ids(h5_path, arr2)

        with h5py.File(str(h5_path), "r") as f:
            stored = f["person_id"][:]

        np.testing.assert_array_equal(stored, arr2)
