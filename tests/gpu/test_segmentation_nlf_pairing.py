"""Pairing WiLoR files with NLF files for segmentation, and honouring stored person ids.

In the gpu tier because vlt.segmentation imports torch, which CI does not install.
No CUDA or model weights are used.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vlt.io.detections import load_detections, save_detections  # noqa: E402
from vlt.segmentation.base import _resolve_nlf_path  # noqa: E402
from vlt.segmentation.h5_loader import (  # noqa: E402
    h5_to_features,
    h5_to_features_multi_person,
    h5_to_features_multi_person_wilor,
)
from vlt.tracking import match_wilor_hands, track_persons  # noqa: E402

T = 4
W, H = 960, 540


def _rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array(
        [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], dtype=np.float32
    )


def _write_wilor(path, person_id=None, primary_person_id=None):
    """Two right hands per frame: slot 0 at the left edge, slot 1 at the centre."""
    valid = np.ones((T, 2), bool)
    boxes = np.tile(np.array([[40, 200, 60, 220], [470, 200, 490, 220]], np.float32), (T, 1, 1))
    handedness = np.ones((T, 2), np.int8)
    go = np.tile(np.eye(3, dtype=np.float32), (T, 2, 1, 1, 1))
    hp = np.empty((T, 2, 15, 3, 3), np.float32)
    hp[:, 0] = _rot_z(0)
    hp[:, 1] = _rot_z(90)  # distinguishable from slot 0
    extra = {} if primary_person_id is None else {"primary_person_id": primary_person_id}
    save_detections(
        path,
        valid=valid,
        fps=25.0,
        extractor="wilor",
        boxes=boxes,
        handedness=handedness,
        person_id=person_id,
        params={"mano/global_orient": go, "mano/hand_pose": hp},
        extra_attrs=extra,
    )
    return path


def _write_nlf(path, valid=None, boxes=None):
    """Two people: slot 0 at the centre, slot 1 at the left edge."""
    if boxes is None:
        boxes = np.array([[430, 100, 530, 500], [0, 100, 100, 500]], np.float32)
    boxes = np.tile(np.asarray(boxes, np.float32), (T, 1, 1))
    save_detections(
        path,
        valid=np.ones((T, 2), bool) if valid is None else valid,
        fps=25.0,
        extractor="nlf",
        boxes=boxes,
        resolution=(H, W),
    )
    return path


class TestResolveNlfPath:
    def test_wilor_file_is_not_paired_with_itself(self, tmp_path):
        # e.g. batch.py's <stem>_wilor_tracked.h5 segmented with nlf_dir = its own folder
        tracked = _write_wilor(tmp_path / "clip_wilor_tracked.h5")
        _write_nlf(tmp_path / "clip_nlf.h5")
        assert _resolve_nlf_path(tracked, tmp_path) is None

    def test_companion_in_same_folder_is_found(self, tmp_path):
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        nlf = _write_nlf(tmp_path / "clip_nlf.h5")
        assert _resolve_nlf_path(wilor, tmp_path) == nlf

    def test_same_name_in_another_folder_is_found(self, tmp_path):
        (tmp_path / "wilor").mkdir()
        (tmp_path / "nlf").mkdir()
        wilor = _write_wilor(tmp_path / "wilor" / "clip.h5")
        nlf = _write_nlf(tmp_path / "nlf" / "clip.h5")
        assert _resolve_nlf_path(wilor, tmp_path / "nlf") == nlf

    def test_same_name_wilor_file_in_another_folder_is_skipped(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        wilor = _write_wilor(tmp_path / "a" / "clip.h5")
        _write_wilor(tmp_path / "b" / "clip.h5")
        assert _resolve_nlf_path(wilor, tmp_path / "b") is None

    def test_explicit_non_nlf_file_is_rejected(self, tmp_path):
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        other = _write_wilor(tmp_path / "other_wilor.h5")
        assert _resolve_nlf_path(wilor, wilor) is None
        assert _resolve_nlf_path(wilor, other) is None

    def test_explicit_nlf_file_is_used(self, tmp_path):
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        nlf = _write_nlf(tmp_path / "body.h5")
        assert _resolve_nlf_path(wilor, nlf) == nlf


class TestStoredPersonIds:
    def test_nlf_route_without_person_ids_tracks_the_centre_person(self, tmp_path):
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        nlf = _write_nlf(tmp_path / "clip_nlf.h5")
        out = h5_to_features_multi_person(wilor, nlf, select_primary=True)
        # the centre hand is WiLoR slot 1, i.e. person 1 once tagged left to right
        tagged = _write_wilor(
            tmp_path / "tagged_wilor.h5", person_id=np.tile([0, 1], (T, 1)).astype(np.int32)
        )
        torch.testing.assert_close(out[""], h5_to_features(tagged, person_id=1))

    def test_nlf_route_uses_stored_signer(self, tmp_path):
        # The caller chose the left-edge person (0); NLF re-tracking would pick the centre one.
        person_id = np.tile([0, 1], (T, 1)).astype(np.int32)
        wilor = _write_wilor(tmp_path / "clip_wilor.h5", person_id=person_id, primary_person_id=0)
        nlf = _write_nlf(tmp_path / "clip_nlf.h5")

        out = h5_to_features_multi_person(wilor, nlf, select_primary=True)
        torch.testing.assert_close(out[""], h5_to_features(wilor, person_id=0))
        assert not torch.equal(out[""], h5_to_features(wilor, person_id=1))

    def test_nlf_route_splits_on_stored_person_ids(self, tmp_path):
        person_id = np.tile([0, 1], (T, 1)).astype(np.int32)
        wilor = _write_wilor(tmp_path / "clip_wilor.h5", person_id=person_id)
        nlf = _write_nlf(tmp_path / "clip_nlf.h5")

        out = h5_to_features_multi_person(wilor, nlf, select_primary=False)
        assert set(out) == {"__person_0", "__person_1"}
        torch.testing.assert_close(out["__person_0"], h5_to_features(wilor, person_id=0))


class TestNlfRouteMatchesTagging:
    def test_one_tracked_person_drops_unmatched_hands(self, tmp_path):
        # NLF sees only the centre person, but WiLoR also has the left-edge person's hand.
        valid = np.zeros((T, 2), bool)
        valid[:, 0] = True
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        nlf = _write_nlf(tmp_path / "clip_nlf.h5", valid=valid)
        expected = _write_wilor(
            tmp_path / "expected_wilor.h5", person_id=np.tile([-1, 0], (T, 1)).astype(np.int32)
        )
        for select_primary in (True, False):
            out = h5_to_features_multi_person(wilor, nlf, select_primary=select_primary)
            assert set(out) == {""}
            torch.testing.assert_close(out[""], h5_to_features(expected, person_id=0))

    def test_same_hands_as_match_wilor_hands(self, tmp_path):
        # Overlapping people: the centre hand lies inside both padded body boxes.
        boxes = [[420, 100, 620, 500], [300, 100, 500, 500]]
        wilor = _write_wilor(tmp_path / "clip_wilor.h5")
        nlf = _write_nlf(tmp_path / "clip_nlf.h5", boxes=boxes)

        wilor_det, nlf_det = load_detections(wilor), load_detections(nlf)
        tracking = track_persons(nlf_det)
        pid = match_wilor_hands(wilor_det, nlf_det, tracking)
        tagged = _write_wilor(tmp_path / "tagged_wilor.h5", person_id=pid)

        out = h5_to_features_multi_person(wilor, nlf, select_primary=False)
        for p in (0, 1):
            torch.testing.assert_close(out[f"__person_{p}"], h5_to_features(tagged, person_id=p))
        primary = h5_to_features_multi_person(wilor, nlf, select_primary=True)
        torch.testing.assert_close(
            primary[""], h5_to_features(tagged, person_id=tracking.primary_person_id)
        )


class TestTaggedFileEdgeCases:
    def test_all_unmatched_gives_zeros(self, tmp_path):
        wilor = _write_wilor(tmp_path / "clip_wilor.h5", person_id=np.full((T, 2), -1, np.int32))
        out = h5_to_features_multi_person_wilor(wilor)
        assert torch.count_nonzero(out[""]) == 0

    def test_primary_without_hands_is_not_replaced(self, tmp_path):
        # Every hand belongs to person 1, but the caller chose person 0 as the signer.
        wilor = _write_wilor(
            tmp_path / "clip_wilor.h5",
            person_id=np.ones((T, 2), np.int32),
            primary_person_id=0,
        )
        out = h5_to_features_multi_person_wilor(wilor, select_primary=True)
        assert torch.count_nonzero(out[""]) == 0


def _write_three_hands(path, person_id=None):
    valid = np.ones((T, 3), bool)
    boxes = np.tile(
        np.array([[40, 200, 60, 220], [470, 200, 490, 220], [600, 200, 620, 220]], np.float32),
        (T, 1, 1),
    )
    save_detections(
        path,
        valid=valid,
        fps=25.0,
        extractor="wilor",
        boxes=boxes,
        handedness=np.tile(np.array([0, 1, 1], np.int8), (T, 1)),
        person_id=person_id,
        params={
            "mano/global_orient": np.tile(np.eye(3, dtype=np.float32), (T, 3, 1, 1, 1)),
            "mano/hand_pose": np.tile(np.eye(3, dtype=np.float32), (T, 3, 15, 1, 1)),
        },
    )
    return path


class TestExtraHandsWarning:
    def test_untagged_file_with_extra_hands_warns(self, tmp_path, caplog):
        path = _write_three_hands(tmp_path / "clip_wilor.h5")
        with caplog.at_level("WARNING", logger="vlt.segmentation.h5_loader"):
            h5_to_features(path)
        assert "more than two hands" in caplog.text

    def test_two_hands_or_filtered_person_does_not_warn(self, tmp_path, caplog):
        two = _write_wilor(tmp_path / "two_wilor.h5")
        tagged = _write_three_hands(
            tmp_path / "tagged_wilor.h5", person_id=np.tile([0, 0, 1], (T, 1)).astype(np.int32)
        )
        with caplog.at_level("WARNING", logger="vlt.segmentation.h5_loader"):
            h5_to_features(two)
            h5_to_features(tagged, person_id=0)
            h5_to_features_multi_person_wilor(tagged)
        assert "more than two hands" not in caplog.text
