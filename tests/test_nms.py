"""Tests for the NMS detector integration."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

# Fixture paths
FIXTURES_DIR = Path(__file__).parent / "fixtures" / "nms"
H5_PATH = FIXTURES_DIR / "M28n_clip.h5"
NLF_PATH = FIXTURES_DIR / "M28n_clip_nlf.h5"
VIDEO_PATH = FIXTURES_DIR / "M28n_clip.mp4"


@pytest.fixture
def h5_path():
    if not H5_PATH.exists():
        pytest.skip(f"NMS fixture not found: {H5_PATH}")
    return str(H5_PATH)


@pytest.fixture
def nlf_path():
    if not NLF_PATH.exists():
        pytest.skip(f"NMS NLF fixture not found: {NLF_PATH}")
    return str(NLF_PATH)


# ============================================================================
# Core module tests
# ============================================================================


class TestModels:
    def test_import_models(self):
        pytest.importorskip("hdf5plugin")
        from sltk.nms.models import BlinkEvent, FrameState, NMSEvent, TrackingQuality

        assert TrackingQuality is not None
        assert BlinkEvent is not None
        assert NMSEvent is not None
        assert FrameState is not None

    def test_constants(self):
        from sltk.nms.constants import ALL_DETECTORS, FPS, THRESHOLD_DEFAULTS

        assert FPS == 25
        assert "nod" in ALL_DETECTORS
        assert "shake" in ALL_DETECTORS
        assert "prominence" in THRESHOLD_DEFAULTS

    def test_package_exports(self):
        pytest.importorskip("hdf5plugin")
        from sltk.nms import ALL_DETECTORS, get_nms_detector, list_nms_detectors

        assert callable(get_nms_detector)
        assert "teaser" in list_nms_detectors()
        assert isinstance(ALL_DETECTORS, set)


class TestLoaders:
    def test_load_teaser_data(self, h5_path):
        from sltk.nms.io.loaders import load_teaser_data

        result = load_teaser_data(h5_path, person="0", load_nms=True)
        assert len(result) == 8

        eyelid, successful_frames, boxes, pose, scores, expression, jaw_pose, quality = result

        assert isinstance(eyelid, np.ndarray)
        assert len(eyelid) > 0
        assert isinstance(successful_frames, np.ndarray)
        assert quality.total_data_frames > 0
        assert quality.total_video_frames > 0

    def test_load_teaser_data_invalid_person(self, h5_path):
        from sltk.nms.io.loaders import load_teaser_data

        with pytest.raises(KeyError, match="Person"):
            load_teaser_data(h5_path, person="999")

    def test_resolve_smpl_path(self, h5_path):
        from sltk.nms.io.loaders import resolve_smpl_path

        # Should find NLF file in same directory
        result = resolve_smpl_path(h5_path)
        assert result is not None
        assert result.exists()
        assert result.name == "M28n_clip_nlf.h5"

    def test_load_smpl_eye_data(self, h5_path, nlf_path):
        from sltk.nms.io.loaders import load_smpl_eye_data, load_teaser_data

        _, successful_frames, boxes, *_ = load_teaser_data(h5_path, "0")

        leye, reye = load_smpl_eye_data(Path(nlf_path), successful_frames, boxes)
        assert leye is not None
        assert reye is not None
        assert leye.shape[0] == len(successful_frames)
        assert leye.shape[1] == 3


class TestProcessing:
    def test_validity_mask(self, h5_path):
        from sltk.nms.io.loaders import load_teaser_data
        from sltk.nms.processing.validity import compute_validity_mask

        eyelid, _, _, pose, scores, *_ = load_teaser_data(h5_path, "0")

        valid = compute_validity_mask(eyelid, scores, pose)
        assert isinstance(valid, np.ndarray)
        assert valid.dtype == bool
        assert len(valid) == len(eyelid)
        assert valid.sum() > 0

    def test_segment_valid_regions(self):
        from sltk.nms.processing.validity import segment_valid_regions

        valid = np.array([False, True, True, True, False, False, True, True, False])
        segments = segment_valid_regions(valid, min_segment=2)
        assert len(segments) > 0
        for start, end in segments:
            assert end > start
            assert end - start >= 2

    def test_mask_to_regions(self):
        from sltk.nms.processing.utils import mask_to_regions

        mask = np.array([False, True, True, False, True])
        regions = mask_to_regions(mask)
        assert regions == [(1, 3), (4, 5)]

    def test_merge_regions(self):
        from sltk.nms.processing.utils import merge_regions

        regions = [(0, 5), (7, 10), (20, 25)]
        merged = merge_regions(regions, gap=3)
        assert merged == [(0, 10), (20, 25)]

    def test_adaptive_thresholds(self, h5_path):
        from sltk.nms.io.loaders import load_teaser_data
        from sltk.nms.processing.adaptive import compute_adaptive_thresholds
        from sltk.nms.processing.validity import compute_validity_mask

        eyelid, _, _, pose, scores, expression, jaw_pose, _ = load_teaser_data(
            h5_path, "0", load_nms=True
        )
        valid = compute_validity_mask(eyelid, scores, pose)

        thresholds = compute_adaptive_thresholds(pose, jaw_pose, expression, valid, eyelid=eyelid)
        assert isinstance(thresholds, dict)
        assert "prominence" in thresholds
        assert all(isinstance(v, float) for v in thresholds.values())


class TestDetectors:
    def test_detect_blinks(self, h5_path):
        from sltk.nms.detectors.blinks import detect_blinks
        from sltk.nms.io.loaders import load_teaser_data
        from sltk.nms.processing.validity import compute_validity_mask, segment_valid_regions

        eyelid, successful_frames, _, pose, scores, *_ = load_teaser_data(h5_path, "0")
        valid = compute_validity_mask(eyelid, scores, pose)
        segments = segment_valid_regions(valid)

        blinks = detect_blinks(eyelid, successful_frames, valid, segments)
        assert isinstance(blinks, list)
        # We expect at least some blinks in the test clip
        assert len(blinks) > 0

        b = blinks[0]
        assert b.start_frame >= 0
        assert b.end_frame >= b.start_frame
        assert b.peak_frame >= b.start_frame
        assert 0 < b.confidence <= 1
        assert b.width_ms > 0

    def test_fps_scales_duration_ms(self):
        """duration_ms must use the supplied fps, not the hardcoded module FPS.

        For the same frame indices, doubling fps (25 -> 50) must halve the
        reported millisecond durations (nms-2 regression).
        """
        from sltk.nms.detectors.head import detect_head_tilts

        # Build a roll signal with a clear sustained tilt away from baseline so
        # the detector emits at least one event.
        signal = np.zeros(80, dtype=np.float64)
        signal[30:50] = 0.5  # sustained tilt region
        successful_frames = np.arange(len(signal))
        valid = np.ones(len(signal), dtype=bool)
        segments = [(0, len(signal))]

        events_25 = detect_head_tilts(
            signal, successful_frames, valid, segments, threshold=0.1, fps=25
        )
        events_50 = detect_head_tilts(
            signal, successful_frames, valid, segments, threshold=0.1, fps=50
        )

        assert events_25, "expected a tilt event at fps=25"
        assert len(events_25) == len(events_50)
        for e25, e50 in zip(events_25, events_50):
            assert e25.start_frame == e50.start_frame
            assert e25.end_frame == e50.end_frame
            assert e50.duration_ms == pytest.approx(e25.duration_ms / 2.0)

    def test_detect_all_nms(self, h5_path):
        from sltk.nms.detectors.pipeline import detect_all_nms
        from sltk.nms.io.loaders import load_teaser_data
        from sltk.nms.processing.validity import compute_validity_mask, segment_valid_regions

        eyelid, successful_frames, _, pose, scores, expression, jaw_pose, _ = load_teaser_data(
            h5_path, "0", load_nms=True
        )
        valid = compute_validity_mask(eyelid, scores, pose, require_eyelid=False)
        segments = segment_valid_regions(valid)

        events = detect_all_nms(
            pose,
            jaw_pose,
            expression,
            successful_frames,
            valid,
            segments,
            detectors={"nod", "shake", "tilt"},
            eyelid=eyelid,
        )
        assert isinstance(events, list)
        # All events have required fields
        for e in events:
            assert e.tier in {"HEAD-NOD", "HEAD-SHAKE", "HEAD-TILT"}
            assert e.start_frame >= 0
            assert e.end_frame >= e.start_frame
            assert 0 <= e.confidence <= 1
            assert len(e.label) > 0


class TestRunner:
    def test_detect_nms_blinks_only(self, h5_path):
        from sltk.nms import get_nms_detector

        blinks, nms_events, quality = get_nms_detector("teaser").detect(h5_path)
        assert isinstance(blinks, list)
        assert isinstance(nms_events, list)
        assert len(nms_events) == 0  # blinks only by default
        assert quality.total_data_frames > 0

    def test_detect_nms_all(self, h5_path):
        from sltk.nms import NMSConfig, get_nms_detector

        det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
        blinks, nms_events, quality = det.detect(h5_path)
        assert isinstance(blinks, list)
        assert isinstance(nms_events, list)
        assert quality.total_data_frames > 0

        # Should have detected some NMS events
        if nms_events:
            e = nms_events[0]
            assert hasattr(e, "tier")
            assert hasattr(e, "start_frame")
            assert hasattr(e, "label")

    def test_detect_nms_specific_detectors(self, h5_path):
        from sltk.nms import NMSConfig, get_nms_detector

        det = get_nms_detector("teaser", config=NMSConfig(detectors={"blink", "nod"}))
        blinks, nms_events, quality = det.detect(h5_path)
        assert isinstance(blinks, list)
        # NMS events should only be HEAD-NOD
        for e in nms_events:
            assert e.tier == "HEAD-NOD"

    def test_detect_nms_file_not_found(self):
        pytest.importorskip("hdf5plugin")
        from sltk.nms import get_nms_detector

        with pytest.raises(FileNotFoundError):
            get_nms_detector("teaser").detect("/nonexistent/file.h5")


class TestExporters:
    def test_export_json(self, h5_path, tmp_path):
        from sltk.nms import NMSConfig, get_nms_detector

        det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
        result = det.detect(h5_path)

        paths = det.export(
            result,
            h5_path,
            output_dir=str(tmp_path),
            formats=["json"],
        )
        assert "json" in paths
        json_path = paths["json"]
        assert Path(json_path).exists()

        with open(json_path) as f:
            data = json.load(f)
        assert "blinks" in data
        assert isinstance(data["blinks"], list)

    def test_export_csv(self, h5_path, tmp_path):
        from sltk.nms import NMSConfig, get_nms_detector

        det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
        result = det.detect(h5_path)

        paths = det.export(
            result,
            h5_path,
            output_dir=str(tmp_path),
            formats=["csv"],
        )
        assert "csv" in paths
        assert Path(paths["csv"]).exists()
        content = Path(paths["csv"]).read_text()
        assert "start_frame" in content

    def test_export_elan(self, h5_path, tmp_path):
        from sltk.nms import NMSConfig, get_nms_detector

        det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
        result = det.detect(h5_path)

        paths = det.export(
            result,
            h5_path,
            output_dir=str(tmp_path),
            formats=["elan"],
            participant_id="M28",
        )
        assert "elan" in paths
        eaf_path = paths["elan"]
        assert Path(eaf_path).exists()

        # Validate XML structure
        tree = ET.parse(eaf_path)
        root = tree.getroot()
        assert root.tag == "ANNOTATION_DOCUMENT"
        assert root.find("HEADER") is not None
        assert root.find("TIME_ORDER") is not None

        # Should have tiers with participant prefix
        tiers = root.findall("TIER")
        if tiers:
            tier_ids = [t.get("TIER_ID") for t in tiers]
            assert any("M28_" in tid for tid in tier_ids)

    def test_export_no_formats(self, h5_path):
        from sltk.nms import DetectionResult, get_nms_detector

        det = get_nms_detector("teaser")
        paths = det.export(DetectionResult([], [], None), h5_path, formats=None)
        assert paths == {}
