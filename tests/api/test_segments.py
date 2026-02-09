"""
Tests for the Segmentation Tool API endpoints.

Tests cover:
- Load segments from ELAN file
- Run segmentation detection
- Batch update segments
- Merge segments
- Split segment
- Export to ELAN (new file)
- Export to ELAN (add tier)
- Evaluate predictions

Author: BE-9 (QA Engineer)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Skip all tests if fastapi not installed
pytest.importorskip("fastapi")

# Mark all tests in this module as API tests
pytestmark = pytest.mark.api

from fastapi.testclient import TestClient

from vltk.api import dependencies as api_deps
from vltk.api.main import app
from vltk.data.core import Segment, SegmentList


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        # Temporarily add /tmp to allowed roots for testing
        original_roots = api_deps.ALLOWED_ROOTS.copy()
        api_deps.ALLOWED_ROOTS.append(tmpdir_path.resolve())
        yield tmpdir_path
        # Restore original roots
        api_deps.ALLOWED_ROOTS.clear()
        api_deps.ALLOWED_ROOTS.extend(original_roots)


@pytest.fixture
def sample_elan_file(temp_dir):
    """Create a sample ELAN file for testing."""
    from vltk.io.elan import write_eaf

    segments = SegmentList(
        [
            Segment(start=0.0, end=1.0, label="HELLO", tier="Gloss", confidence=0.95),
            Segment(start=1.5, end=2.5, label="WORLD", tier="Gloss", confidence=0.88),
            Segment(start=3.0, end=4.0, label="TEST", tier="Gloss", confidence=0.92),
            Segment(start=0.0, end=4.0, label="Hello world test", tier="Translation"),
        ]
    )

    path = temp_dir / "test_annotations.eaf"
    write_eaf(segments, path, author="TestAuthor")
    return path


@pytest.fixture
def sample_multi_tier_elan_file(temp_dir):
    """Create a sample ELAN file with multiple tiers for testing."""
    from vltk.io.elan import write_eaf

    segments = SegmentList(
        [
            Segment(start=0.0, end=1.0, label="HELLO", tier="gloss-rh"),
            Segment(start=0.5, end=1.5, label="WAVE", tier="gloss-lh"),
            Segment(start=0.0, end=3.0, label="Hello there", tier="translation"),
            Segment(start=1.5, end=2.5, label="WORLD", tier="gloss-rh"),
            Segment(start=2.0, end=3.0, label="POINT", tier="gloss-lh"),
        ]
    )

    path = temp_dir / "multi_tier_test.eaf"
    write_eaf(segments, path, author="TestAuthor")
    return path


@pytest.fixture
def reference_elan_file(temp_dir):
    """Create a reference ELAN file for evaluation testing."""
    from vltk.io.elan import write_eaf

    segments = SegmentList(
        [
            Segment(start=0.0, end=1.1, label="HELLO", tier="Gloss"),
            Segment(start=1.4, end=2.6, label="WORLD", tier="Gloss"),
            Segment(start=2.9, end=4.1, label="TEST", tier="Gloss"),
        ]
    )

    path = temp_dir / "reference.eaf"
    write_eaf(segments, path, author="Reference")
    return path


@pytest.fixture
def prediction_elan_file(temp_dir):
    """Create a prediction ELAN file for evaluation testing."""
    from vltk.io.elan import write_eaf

    segments = SegmentList(
        [
            Segment(start=0.05, end=0.95, label="SIGN1", tier="Gloss"),
            Segment(start=1.5, end=2.5, label="SIGN2", tier="Gloss"),
            Segment(start=3.0, end=4.0, label="SIGN3", tier="Gloss"),
        ]
    )

    path = temp_dir / "predictions.eaf"
    write_eaf(segments, path, author="AI")
    return path


@pytest.fixture
def mock_angle_features(temp_dir):
    """Create mock angle feature file for segmentation testing."""
    import torch

    features = torch.randn(100, 104)  # 100 frames, 104 angle features
    path = temp_dir / "angle_features.pt"
    torch.save(features, path)
    return path


@pytest.fixture
def mock_hamer_features(temp_dir):
    """Create mock HaMeR feature file for segmentation testing."""
    import lzma
    import pickle

    features = np.random.randn(100, 288).astype(np.float32)  # 100 frames, 288 HaMeR features
    path = temp_dir / "hamer_features.lzma"
    with lzma.open(path, "wb") as f:
        pickle.dump(features, f)
    return path


@pytest.fixture
def sample_segment_data():
    """Create sample segment data for API requests."""
    return [
        {"start": 0.0, "end": 1.0, "label": "HELLO", "tier": "Gloss", "confidence": 0.95},
        {"start": 1.5, "end": 2.5, "label": "WORLD", "tier": "Gloss", "confidence": 0.88},
        {"start": 3.0, "end": 4.0, "label": "TEST", "tier": "Gloss", "confidence": 0.92},
    ]


# ============================================================================
# Test Load Segments from ELAN File
# ============================================================================


class TestLoadSegments:
    """Tests for loading segments from ELAN files."""

    def test_load_segments_success(self, client, sample_elan_file):
        """Test successfully loading segments from an ELAN file."""
        response = client.get(f"/api/segments/load?path={sample_elan_file}")

        assert response.status_code == 200
        data = response.json()

        assert "segments" in data
        assert "count" in data
        assert "tiers" in data
        assert "metadata" in data

        assert data["count"] == 4
        assert set(data["tiers"]) == {"Gloss", "Translation"}

        # Verify segment structure
        for seg in data["segments"]:
            assert "start" in seg
            assert "end" in seg
            assert "tier" in seg
            assert seg["end"] > seg["start"]

    def test_load_segments_with_multiple_tiers(self, client, sample_multi_tier_elan_file):
        """Test loading segments from a multi-tier ELAN file."""
        response = client.get(f"/api/segments/load?path={sample_multi_tier_elan_file}")

        assert response.status_code == 200
        data = response.json()

        assert data["count"] == 5
        assert set(data["tiers"]) == {"gloss-rh", "gloss-lh", "translation"}

    def test_load_segments_missing_file(self, client, temp_dir):
        """Test loading segments from a non-existent file."""
        nonexistent_path = temp_dir / "nonexistent.eaf"
        response = client.get(f"/api/segments/load?path={nonexistent_path}")

        assert response.status_code == 404

    def test_load_segments_invalid_path(self, client):
        """Test loading segments with path outside allowed directories."""
        response = client.get("/api/segments/load?path=/etc/passwd")

        # Should return 403 (forbidden) for path outside allowed roots
        assert response.status_code == 403

    def test_load_segments_path_traversal_blocked(self, client, temp_dir):
        """Test that path traversal attempts are blocked."""
        malicious_path = str(temp_dir) + "/../../../etc/passwd"
        response = client.get(f"/api/segments/load?path={malicious_path}")

        assert response.status_code == 403

    def test_load_segments_metadata(self, client, sample_elan_file):
        """Test that metadata is correctly extracted from ELAN file."""
        response = client.get(f"/api/segments/load?path={sample_elan_file}")

        assert response.status_code == 200
        data = response.json()

        assert "metadata" in data
        assert data["metadata"]["author"] == "TestAuthor"


# ============================================================================
# Test Segmentation Detection
# ============================================================================


class TestSegmentationDetection:
    """Tests for automatic segmentation detection."""

    def test_detect_segments_invalid_paths(self, client, temp_dir):
        """Test segmentation with invalid feature file paths."""
        request_data = {
            "angle_features_path": str(temp_dir / "nonexistent_angles.pt"),
            "hamer_features_path": str(temp_dir / "nonexistent_hamer.lzma"),
            "fps": 25.0,
            "min_segment_duration": 0.1,
        }

        response = client.post("/api/segments/detect", json=request_data)

        # Should fail since files don't exist
        assert response.status_code == 500

    @patch("vltk.segmentation.SignSegmenter")
    def test_detect_segments_mocked(self, mock_segmenter_cls, client, temp_dir):
        """Test segmentation with mocked SignSegmenter."""
        import lzma
        import pickle
        import torch

        # Create actual mock feature files with valid data
        angle_path = temp_dir / "angles.pt"
        hamer_path = temp_dir / "hamer.lzma"

        # Create valid angle features (dict format)
        angle_data = {
            "body_angles": np.zeros((100, 22), dtype=np.float32),
            "right_angles": np.zeros((100, 41), dtype=np.float32),
            "left_angles": np.zeros((100, 41), dtype=np.float32),
        }
        torch.save(angle_data, angle_path)

        # Create valid hamer features
        hamer_data = {"features": np.zeros((100, 288), dtype=np.float32)}
        with lzma.open(hamer_path, "wb") as f:
            pickle.dump(hamer_data, f)

        # Mock the SignSegmenter instance and its segment method
        mock_segmenter = MagicMock()
        mock_segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="Sign", tier="Sign", confidence=0.85),
                Segment(start=1.5, end=2.5, label="Sign", tier="Sign", confidence=0.92),
            ]
        )
        mock_segmenter.segment.return_value = mock_segments
        mock_segmenter_cls.return_value = mock_segmenter

        request_data = {
            "angle_features_path": str(angle_path),
            "hamer_features_path": str(hamer_path),
            "fps": 25.0,
            "min_segment_duration": 0.1,
        }

        response = client.post("/api/segments/detect", json=request_data)

        assert response.status_code == 200
        data = response.json()

        assert "segments" in data
        assert "count" in data
        assert data["count"] == 2

    def test_detect_segments_with_custom_parameters(self, client, temp_dir):
        """Test segmentation with custom parameters."""
        angle_path = temp_dir / "angles.pt"
        hamer_path = temp_dir / "hamer.lzma"

        request_data = {
            "angle_features_path": str(angle_path),
            "hamer_features_path": str(hamer_path),
            "fps": 30.0,
            "min_segment_duration": 0.2,
            "model_path": "/some/model/path",
        }

        # The request should process even if files don't exist (validation is at detection time)
        response = client.post("/api/segments/detect", json=request_data)

        # Will fail due to missing files, but validates request structure
        assert response.status_code == 500


# ============================================================================
# Test Batch Update Segments
# ============================================================================


class TestBatchUpdateSegments:
    """Tests for batch segment updates."""

    # Note: If batch_update endpoint exists, these tests should be implemented
    # Based on current segments.py, this endpoint may need to be added

    def test_batch_update_segments_structure(self, sample_segment_data):
        """Test that segment data structure is valid."""
        for seg in sample_segment_data:
            assert "start" in seg
            assert "end" in seg
            assert seg["end"] > seg["start"]
            if "confidence" in seg:
                assert 0.0 <= seg["confidence"] <= 1.0


# ============================================================================
# Test Merge Segments
# ============================================================================


class TestMergeSegments:
    """Tests for segment merging functionality."""

    def test_merge_segments_unit_logic(self):
        """Test merge logic at the unit level."""
        from vltk.segmentation import postprocess_segments

        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign", confidence=0.8),
                Segment(start=1.05, end=2.0, label="B", tier="Sign", confidence=0.9),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        # Segments within threshold should be merged
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 2.0
        assert result[0].confidence == 0.9  # Max confidence preserved

    def test_merge_segments_preserves_tier(self):
        """Test that tier is preserved during merge."""
        from vltk.segmentation import postprocess_segments

        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="CustomTier"),
                Segment(start=1.05, end=2.0, label="B", tier="CustomTier"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert result[0].tier == "CustomTier"

    def test_merge_segments_no_merge_large_gap(self):
        """Test that segments with large gaps are not merged."""
        from vltk.segmentation import postprocess_segments

        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=2.0, end=3.0, label="B", tier="Sign"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 2


# ============================================================================
# Test Split Segment
# ============================================================================


class TestSplitSegment:
    """Tests for segment splitting functionality."""

    def test_split_segment_unit_logic(self):
        """Test splitting a segment at a specific time point."""
        original = Segment(start=0.0, end=2.0, label="TEST", tier="Gloss", confidence=0.9)
        split_time = 1.0

        # Create two new segments from the split
        first_half = Segment(
            start=original.start,
            end=split_time,
            label=original.label,
            tier=original.tier,
            confidence=original.confidence,
        )
        second_half = Segment(
            start=split_time,
            end=original.end,
            label=original.label,
            tier=original.tier,
            confidence=original.confidence,
        )

        assert first_half.duration == 1.0
        assert second_half.duration == 1.0
        assert first_half.end == second_half.start

    def test_split_segment_preserves_metadata(self):
        """Test that split preserves segment properties."""
        original = Segment(
            start=0.0,
            end=2.0,
            label="HELLO",
            tier="Gloss",
            confidence=0.85,
            metadata={"annotation_id": "a1"},
        )
        split_time = 0.5

        first = Segment(
            start=original.start,
            end=split_time,
            label=original.label,
            tier=original.tier,
            confidence=original.confidence,
        )

        assert first.label == "HELLO"
        assert first.tier == "Gloss"
        assert first.confidence == 0.85


# ============================================================================
# Test Export to ELAN (New File)
# ============================================================================


class TestExportToElan:
    """Tests for exporting segments to ELAN format."""

    def test_export_segments_success(self, client, temp_dir, sample_segment_data):
        """Test successfully exporting segments to a new ELAN file."""
        output_path = str(temp_dir / "exported.eaf")

        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["status"] == "success"
        assert data["path"] == output_path

        # Verify file was created
        assert Path(output_path).exists()

    def test_export_segments_with_video_link(self, client, temp_dir, sample_segment_data):
        """Test exporting segments with video link."""
        output_path = str(temp_dir / "exported_with_video.eaf")
        video_path = str(temp_dir / "test_video.mp4")

        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path, "video_path": video_path},
        )

        assert response.status_code == 200

        # Verify video link is in the exported file
        from vltk.io.elan import get_eaf_metadata

        metadata = get_eaf_metadata(output_path)
        assert len(metadata["media_files"]) == 1
        assert "test_video.mp4" in metadata["media_files"][0]["relative_url"]

    def test_export_segments_invalid_output_path(self, client, sample_segment_data):
        """Test export with invalid output path."""
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": "/nonexistent/path/output.eaf"},
        )

        # Should fail due to invalid path
        assert response.status_code in [400, 403, 500]

    def test_export_segments_empty_list(self, client, temp_dir):
        """Test exporting an empty segment list."""
        output_path = str(temp_dir / "empty.eaf")

        response = client.post(
            "/api/segments/export",
            json=[],
            params={"output_path": output_path},
        )

        assert response.status_code == 200
        assert Path(output_path).exists()

    def test_export_roundtrip(self, client, temp_dir, sample_segment_data):
        """Test export and reload roundtrip preserves data."""
        output_path = str(temp_dir / "roundtrip.eaf")

        # Export
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path},
        )
        assert response.status_code == 200

        # Reload
        response = client.get(f"/api/segments/load?path={output_path}")
        assert response.status_code == 200
        data = response.json()

        # Verify count matches
        assert data["count"] == len(sample_segment_data)

    def test_export_output_path_traversal_blocked(self, client, temp_dir, sample_segment_data):
        """Test that path traversal in output_path is blocked (CRIT-003)."""
        malicious_output = str(temp_dir) + "/../../../tmp/malicious.eaf"
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": malicious_output},
        )
        # Should be blocked with 403 Forbidden
        assert response.status_code == 403
        assert "traversal" in response.json()["detail"].lower()

    def test_export_video_path_traversal_blocked(self, client, temp_dir, sample_segment_data):
        """Test that path traversal in video_path is blocked (CRIT-003)."""
        output_path = str(temp_dir / "output.eaf")
        malicious_video = "/../../../etc/passwd"
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path, "video_path": malicious_video},
        )
        # Should be blocked with 403 Forbidden
        assert response.status_code == 403
        assert "traversal" in response.json()["detail"].lower()

    def test_export_video_path_null_byte_blocked(self, client, temp_dir, sample_segment_data):
        """Test that null bytes in video_path are blocked (CRIT-003)."""
        output_path = str(temp_dir / "output.eaf")
        malicious_video = "/home/user/video.mp4\x00.txt"
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path, "video_path": malicious_video},
        )
        # Should be blocked with 403 Forbidden
        assert response.status_code == 403
        assert "null" in response.json()["detail"].lower()

    def test_export_video_path_outside_allowed_blocked(self, client, temp_dir, sample_segment_data):
        """Test that video_path outside allowed directories is blocked (CRIT-003)."""
        output_path = str(temp_dir / "output.eaf")
        malicious_video = "/etc/passwd"
        response = client.post(
            "/api/segments/export",
            json=sample_segment_data,
            params={"output_path": output_path, "video_path": malicious_video},
        )
        # Should be blocked with 403 Forbidden
        assert response.status_code == 403


# ============================================================================
# Test Export Path Security for Other Endpoints (CRIT-003)
# ============================================================================


class TestExportPathSecurity:
    """Tests for path security in all export-related endpoints (CRIT-003)."""

    def test_export_validated_output_path_traversal_blocked(self, client, temp_dir):
        """Test path traversal in /export-validated output_path is blocked."""
        segments = [
            {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
        ]
        malicious_output = str(temp_dir) + "/../../../tmp/malicious.eaf"
        response = client.post(
            "/api/segments/export-validated",
            json=segments,
            params={"output_path": malicious_output, "format": "eaf"},
        )
        # Should be blocked
        assert response.status_code in [400, 403, 422]

    def test_export_validated_video_path_traversal_blocked(self, client, temp_dir):
        """Test path traversal in /export-validated video_path is blocked."""
        segments = [
            {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
        ]
        output_path = str(temp_dir / "output.eaf")
        malicious_video = "/../../../etc/passwd"
        response = client.post(
            "/api/segments/export-validated",
            json=segments,
            params={"output_path": output_path, "format": "eaf", "video_path": malicious_video},
        )
        # Should be blocked
        assert response.status_code == 403

    def test_export_with_tier_video_path_traversal_blocked(self, client, temp_dir):
        """Test path traversal in /export-with-tier video_path is blocked."""
        segments = [
            {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
        ]
        output_path = str(temp_dir / "new_file.eaf")
        malicious_video = "/../../../etc/passwd"
        response = client.post(
            "/api/segments/export-with-tier",
            json=segments,
            params={
                "output_path": output_path,
                "tier_name": "AI_Segmentation",
                "video_path": malicious_video,
            },
        )
        # Should be blocked
        assert response.status_code == 403

    def test_batch_update_video_path_traversal_blocked(self, client, temp_dir):
        """Test path traversal in /batch/update video_path is blocked."""
        request = {
            "segments": [
                {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
            ],
            "output_path": str(temp_dir / "output.eaf"),
            "video_path": "/../../../etc/passwd",
        }
        response = client.post("/api/segments/batch/update", json=request)
        # Should be blocked
        assert response.status_code == 403


# ============================================================================
# Test Export to ELAN (Add Tier)
# ============================================================================


class TestAddTierToElan:
    """Tests for adding a tier to an existing ELAN file."""

    def test_add_tier_to_elan_unit(self, sample_elan_file, temp_dir):
        """Test adding a tier to existing ELAN file at unit level."""
        from vltk.io.elan import add_tier_to_eaf, read_eaf

        new_segments = SegmentList(
            [
                Segment(start=0.5, end=1.5, label="AI_SIGN_1", tier="AI_Segmentation"),
                Segment(start=2.0, end=3.0, label="AI_SIGN_2", tier="AI_Segmentation"),
            ]
        )

        output_path = temp_dir / "with_ai_tier.eaf"

        result = add_tier_to_eaf(
            sample_elan_file, new_segments, output_path, tier_name="AI_Segmentation"
        )

        assert result.exists()

        # Load and verify
        loaded = read_eaf(output_path)
        assert "AI_Segmentation" in loaded.tiers
        ai_segments = loaded.filter_by_tier("AI_Segmentation")
        assert len(ai_segments) == 2

    def test_add_tier_preserves_original_content(self, sample_elan_file, temp_dir):
        """Test that adding a tier preserves original content."""
        from vltk.io.elan import add_tier_to_eaf, read_eaf

        # Read original
        original = read_eaf(sample_elan_file)
        original_count = len(original)

        new_segments = SegmentList(
            [
                Segment(start=0.5, end=1.5, label="NEW", tier="NewTier"),
            ]
        )

        output_path = temp_dir / "preserved.eaf"
        add_tier_to_eaf(sample_elan_file, new_segments, output_path, tier_name="NewTier")

        # Load modified
        modified = read_eaf(output_path)

        # Should have original + new segments
        assert len(modified) == original_count + 1
        assert "NewTier" in modified.tiers

    def test_add_tier_same_path_blocked(self, sample_elan_file):
        """Test that overwriting source file is blocked."""
        from vltk.io.elan import add_tier_to_eaf

        new_segments = SegmentList(
            [
                Segment(start=0.5, end=1.5, label="NEW", tier="NewTier"),
            ]
        )

        with pytest.raises(ValueError, match="cannot be the same"):
            add_tier_to_eaf(sample_elan_file, new_segments, sample_elan_file)

    def test_add_tier_unique_naming(self, sample_elan_file, temp_dir):
        """Test that duplicate tier names are made unique."""
        from vltk.io.elan import add_tier_to_eaf, read_eaf

        # First add
        new_segments = SegmentList(
            [
                Segment(start=0.5, end=1.5, label="V1", tier="Gloss"),
            ]
        )

        output1 = temp_dir / "first_add.eaf"
        add_tier_to_eaf(sample_elan_file, new_segments, output1, tier_name="Gloss")

        loaded = read_eaf(output1)
        tiers = loaded.tiers

        # Should have original Gloss plus a uniquely named new tier
        gloss_tiers = [t for t in tiers if t.startswith("Gloss")]
        assert len(gloss_tiers) >= 2  # Original + renamed new one


# ============================================================================
# Test Evaluate Predictions
# ============================================================================


class TestEvaluatePredictions:
    """Tests for segmentation evaluation endpoint."""

    def test_evaluate_predictions_success(self, client, prediction_elan_file, reference_elan_file):
        """Test successful evaluation of predictions against references."""
        request_data = {
            "predictions_path": str(prediction_elan_file),
            "references_path": str(reference_elan_file),
            "tolerance_sec": 0.2,
        }

        response = client.post("/api/segments/evaluate", json=request_data)

        assert response.status_code == 200
        data = response.json()

        # Verify metric keys
        assert "boundary_precision" in data
        assert "boundary_recall" in data
        assert "boundary_f1" in data
        assert "mean_iou" in data

        # Verify values are in valid range
        for key in ["boundary_precision", "boundary_recall", "boundary_f1", "mean_iou"]:
            assert 0.0 <= data[key] <= 1.0

    def test_evaluate_predictions_strict_tolerance(
        self, client, prediction_elan_file, reference_elan_file
    ):
        """Test evaluation with strict tolerance."""
        # With very strict tolerance, metrics should be lower
        strict_response = client.post(
            "/api/segments/evaluate",
            json={
                "predictions_path": str(prediction_elan_file),
                "references_path": str(reference_elan_file),
                "tolerance_sec": 0.01,
            },
        )

        # With lenient tolerance, metrics should be higher
        lenient_response = client.post(
            "/api/segments/evaluate",
            json={
                "predictions_path": str(prediction_elan_file),
                "references_path": str(reference_elan_file),
                "tolerance_sec": 0.5,
            },
        )

        assert strict_response.status_code == 200
        assert lenient_response.status_code == 200

        strict_data = strict_response.json()
        lenient_data = lenient_response.json()

        # Lenient should generally have better or equal scores
        assert lenient_data["boundary_f1"] >= strict_data["boundary_f1"]

    def test_evaluate_predictions_missing_file(self, client, temp_dir, prediction_elan_file):
        """Test evaluation with missing reference file."""
        request_data = {
            "predictions_path": str(prediction_elan_file),
            "references_path": str(temp_dir / "nonexistent.eaf"),
            "tolerance_sec": 0.1,
        }

        response = client.post("/api/segments/evaluate", json=request_data)

        assert response.status_code == 500

    def test_evaluate_predictions_invalid_path(self, client, prediction_elan_file):
        """Test evaluation with path outside allowed directories."""
        request_data = {
            "predictions_path": str(prediction_elan_file),
            "references_path": "/etc/passwd",
            "tolerance_sec": 0.1,
        }

        response = client.post("/api/segments/evaluate", json=request_data)

        # Should fail with path validation error
        assert response.status_code in [403, 500]


# ============================================================================
# Test Segment Metrics
# ============================================================================


class TestSegmentMetrics:
    """Tests for segmentation metrics at the unit level."""

    def test_boundary_f1_perfect_match(self):
        """Test boundary F1 with perfect predictions."""
        from vltk.metrics.segmentation import segmentation_metrics

        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=1.5, end=2.5, label="B"),
            ]
        )

        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=1.5, end=2.5, label="B"),
            ]
        )

        metrics = segmentation_metrics(predictions, references, tolerance_sec=0.1)

        assert metrics["boundary_f1"] == 1.0
        assert metrics["mean_iou"] == 1.0

    def test_boundary_f1_partial_match(self):
        """Test boundary F1 with partial overlap."""
        from vltk.metrics.segmentation import segmentation_metrics

        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),  # Different timing
            ]
        )

        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=1.5, end=2.5, label="B"),
            ]
        )

        metrics = segmentation_metrics(predictions, references, tolerance_sec=0.1)

        assert 0.0 < metrics["boundary_f1"] < 1.0

    def test_boundary_f1_no_predictions(self):
        """Test boundary F1 with empty predictions."""
        from vltk.metrics.segmentation import segmentation_metrics

        predictions = SegmentList([])
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
            ]
        )

        metrics = segmentation_metrics(predictions, references, tolerance_sec=0.1)

        assert metrics["boundary_precision"] == 0.0
        assert metrics["boundary_recall"] == 0.0
        assert metrics["boundary_f1"] == 0.0

    def test_segment_iou_calculation(self):
        """Test segment IoU calculation."""
        from vltk.metrics.segmentation import segment_iou

        # 50% overlap
        predictions = SegmentList([Segment(start=0.0, end=2.0, label="A")])
        references = SegmentList([Segment(start=1.0, end=3.0, label="A")])

        iou = segment_iou(predictions, references)

        # Intersection: 1.0-2.0 = 1.0 seconds
        # Union: 0.0-3.0 = 3.0 seconds
        # IoU = 1.0 / 3.0 = 0.333...
        assert abs(iou - 0.333) < 0.01


# ============================================================================
# Test Edge Cases and Error Handling
# ============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_segment_with_zero_duration(self):
        """Test handling of zero-duration segments."""
        # Zero duration segment should raise an error
        # since end must be > start based on Segment validation
        seg = Segment(start=1.0, end=1.0, label="POINT")  # This is allowed (zero duration)
        assert seg.duration == 0.0

    def test_segment_with_long_duration(self):
        """Test handling of very long segments."""
        seg = Segment(start=0.0, end=3600.0, label="LONG")  # 1 hour
        assert seg.duration == 3600.0

    def test_segment_with_unicode_label(self):
        """Test handling of unicode labels."""
        seg = Segment(start=0.0, end=1.0, label="Bonjour monde")
        assert seg.label == "Bonjour monde"

    def test_segment_with_special_characters(self):
        """Test handling of special characters in labels."""
        seg = Segment(start=0.0, end=1.0, label='TEST "QUOTED" & <tagged>')
        assert seg.label == 'TEST "QUOTED" & <tagged>'

    def test_overlapping_segments(self):
        """Test handling of overlapping segments."""
        seg1 = Segment(start=0.0, end=2.0, label="A")
        seg2 = Segment(start=1.0, end=3.0, label="B")

        assert seg1.overlaps(seg2)
        assert seg2.overlaps(seg1)

        intersection = seg1.intersection(seg2)
        assert intersection is not None
        assert intersection.start == 1.0
        assert intersection.end == 2.0

    def test_non_overlapping_segments(self):
        """Test non-overlapping segments."""
        seg1 = Segment(start=0.0, end=1.0, label="A")
        seg2 = Segment(start=2.0, end=3.0, label="B")

        assert not seg1.overlaps(seg2)
        assert seg1.intersection(seg2) is None

    def test_segment_validation_invalid_times(self):
        """Test that invalid segment times raise errors."""
        with pytest.raises(ValueError):
            Segment(start=-1.0, end=1.0, label="A")  # Negative start

        with pytest.raises(ValueError):
            Segment(start=2.0, end=1.0, label="A")  # End before start

    def test_segment_list_filtering(self):
        """Test SegmentList filtering methods."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Tier1", confidence=0.5),
                Segment(start=1.0, end=2.0, label="B", tier="Tier2", confidence=0.8),
                Segment(start=2.0, end=3.0, label="A", tier="Tier1", confidence=0.9),
            ]
        )

        # Filter by tier
        tier1 = segments.filter_by_tier("Tier1")
        assert len(tier1) == 2

        # Filter by label
        label_a = segments.filter_by_label("A")
        assert len(label_a) == 2

        # Filter by confidence
        high_conf = segments.filter_by_confidence(0.7)
        assert len(high_conf) == 2

        # Filter by duration
        long_segs = segments.filter_by_duration(min_duration=0.5)
        assert len(long_segs) == 3


# ============================================================================
# Test API Model Validation
# ============================================================================


class TestAPIModelValidation:
    """Tests for API model validation."""

    def test_segment_data_model_defaults(self):
        """Test SegmentData model with default values."""
        from vltk.api.models import SegmentData

        seg = SegmentData(start=0.0, end=1.0)

        assert seg.start == 0.0
        assert seg.end == 1.0
        assert seg.label is None
        assert seg.confidence is None
        assert seg.tier == "default"

    def test_segment_data_model_full(self):
        """Test SegmentData model with all values."""
        from vltk.api.models import SegmentData

        seg = SegmentData(
            start=0.5, end=2.5, label="TEST", confidence=0.95, tier="CustomTier"
        )

        assert seg.start == 0.5
        assert seg.end == 2.5
        assert seg.label == "TEST"
        assert seg.confidence == 0.95
        assert seg.tier == "CustomTier"

    def test_segmentation_request_model(self):
        """Test SegmentationRequest model."""
        from vltk.api.models import SegmentationRequest

        req = SegmentationRequest(
            angle_features_path="/path/to/angles.pt",
            hamer_features_path="/path/to/hamer.lzma",
            fps=30.0,
            min_segment_duration=0.15,
        )

        assert req.fps == 30.0
        assert req.min_segment_duration == 0.15

    def test_segmentation_request_model_defaults(self):
        """Test SegmentationRequest model with defaults."""
        from vltk.api.models import SegmentationRequest

        req = SegmentationRequest(
            angle_features_path="/path/to/angles.pt",
            hamer_features_path="/path/to/hamer.lzma",
        )

        assert req.fps == 25.0
        assert req.min_segment_duration == 0.1
        assert req.model_path is None

    def test_segmentation_eval_request_model(self):
        """Test SegmentationEvalRequest model."""
        from vltk.api.models import SegmentationEvalRequest

        req = SegmentationEvalRequest(
            predictions_path="/path/to/preds.eaf",
            references_path="/path/to/refs.eaf",
            tolerance_sec=0.15,
        )

        assert req.tolerance_sec == 0.15

    def test_segmentation_eval_request_model_defaults(self):
        """Test SegmentationEvalRequest model with defaults."""
        from vltk.api.models import SegmentationEvalRequest

        req = SegmentationEvalRequest(
            predictions_path="/path/to/preds.eaf",
            references_path="/path/to/refs.eaf",
        )

        assert req.tolerance_sec == 0.1


# ============================================================================
# Test Concurrent Requests
# ============================================================================


class TestConcurrentRequests:
    """Tests for concurrent API request handling."""

    def test_concurrent_segment_loads(self, client, sample_elan_file):
        """Test loading segments from multiple concurrent requests."""
        import concurrent.futures

        def load_segments():
            response = client.get(f"/api/segments/load?path={sample_elan_file}")
            return response.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(load_segments) for _ in range(10)]
            results = [f.result() for f in futures]

        assert all(status == 200 for status in results)


# ============================================================================
# Test Background Job Endpoints
# ============================================================================


class TestSegmentationJobEndpoints:
    """Tests for background segmentation job endpoints."""

    def test_segmentation_job_request_model(self):
        """Test SegmentationJobRequest Pydantic model."""
        from vltk.api.models import SegmentationJobRequest

        req = SegmentationJobRequest(
            angle_features_path="/path/to/angles.pt",
            hamer_features_path="/path/to/hamer.lzma",
            fps=30.0,
            min_segment_duration=0.2,
            merge_threshold=0.2,
            model_path="/path/to/model.ckpt",
            output_path="/path/to/output.eaf",
        )

        assert req.angle_features_path == "/path/to/angles.pt"
        assert req.hamer_features_path == "/path/to/hamer.lzma"
        assert req.fps == 30.0
        assert req.min_segment_duration == 0.2
        assert req.merge_threshold == 0.2
        assert req.model_path == "/path/to/model.ckpt"
        assert req.output_path == "/path/to/output.eaf"

    def test_segmentation_job_request_defaults(self):
        """Test SegmentationJobRequest with default values."""
        from vltk.api.models import SegmentationJobRequest

        req = SegmentationJobRequest(
            angle_features_path="/path/to/angles.pt",
            hamer_features_path="/path/to/hamer.lzma",
        )

        assert req.fps == 25.0
        assert req.min_segment_duration == 0.1
        assert req.merge_threshold == 0.15
        assert req.model_path is None
        assert req.output_path is None
        assert req.video_path is None

    def test_segmentation_job_response_model(self):
        """Test SegmentationJobResponse Pydantic model."""
        from vltk.api.models import SegmentationJobResponse

        resp = SegmentationJobResponse(
            job_id="abc123",
            status="running",
            created_at="2025-01-01T00:00:00",
            progress_percent=45.5,
            current_step="Running inference",
            total_frames=1000,
            processed_frames=455,
        )

        assert resp.job_id == "abc123"
        assert resp.status == "running"
        assert resp.progress_percent == 45.5
        assert resp.current_step == "Running inference"
        assert resp.total_frames == 1000
        assert resp.processed_frames == 455

    def test_segmentation_job_list_response_model(self):
        """Test SegmentationJobListResponse Pydantic model."""
        from vltk.api.models import SegmentationJobListResponse, SegmentationJobResponse

        job1 = SegmentationJobResponse(
            job_id="job1",
            status="completed",
            created_at="2025-01-01T00:00:00",
            segment_count=10,
        )
        job2 = SegmentationJobResponse(
            job_id="job2",
            status="running",
            created_at="2025-01-01T01:00:00",
            progress_percent=50.0,
        )

        resp = SegmentationJobListResponse(jobs=[job1, job2], total=2)

        assert len(resp.jobs) == 2
        assert resp.total == 2
        assert resp.jobs[0].job_id == "job1"
        assert resp.jobs[1].job_id == "job2"

    def test_list_segmentation_jobs_empty(self, client):
        """Test listing segmentation jobs when none exist."""
        # This may return existing jobs from other tests, so we just check structure
        response = client.get("/api/segments/detect/jobs")
        assert response.status_code == 200
        data = response.json()
        assert "jobs" in data
        assert "total" in data
        assert isinstance(data["jobs"], list)
        assert isinstance(data["total"], int)

    def test_list_segmentation_jobs_with_status_filter(self, client):
        """Test listing segmentation jobs with status filter."""
        response = client.get("/api/segments/detect/jobs?status=completed")
        assert response.status_code == 200
        data = response.json()
        assert "jobs" in data
        # All returned jobs should have completed status
        for job in data["jobs"]:
            assert job["status"] == "completed"

    def test_list_segmentation_jobs_invalid_status(self, client):
        """Test listing jobs with invalid status returns error."""
        response = client.get("/api/segments/detect/jobs?status=invalid_status")
        assert response.status_code == 400

    def test_get_nonexistent_job(self, client):
        """Test getting a job that doesn't exist."""
        response = client.get("/api/segments/detect/job/nonexistent_id_12345")
        assert response.status_code == 404

    def test_cancel_nonexistent_job(self, client):
        """Test cancelling a job that doesn't exist."""
        response = client.post("/api/segments/detect/job/nonexistent_id_12345/cancel")
        assert response.status_code == 404

    def test_start_segmentation_job_missing_files(self, client, temp_dir):
        """Test starting a job with non-existent feature files."""
        # Files don't exist
        response = client.post(
            "/api/segments/detect/job",
            json={
                "angle_features_path": str(temp_dir / "nonexistent_angles.pt"),
                "hamer_features_path": str(temp_dir / "nonexistent_hamer.lzma"),
            },
        )
        # Should fail because files don't exist
        assert response.status_code in [400, 404, 500]

    def test_start_segmentation_job_path_outside_allowed(self, client):
        """Test starting a job with paths outside allowed roots."""
        response = client.post(
            "/api/segments/detect/job",
            json={
                "angle_features_path": "/etc/passwd",
                "hamer_features_path": "/etc/shadow",
            },
        )
        # Should be blocked by path validation
        assert response.status_code in [400, 403]


# ============================================================================
# Test Session-Based Segment Editing Endpoints (CRIT-001, CRIT-002 fixes)
# ============================================================================


class TestSessionBasedEditing:
    """Tests for session-based segment editing endpoints.

    These tests verify the fixes for:
    - CRIT-001: Missing Segment Persistence API Endpoints
    - CRIT-002: No Segment ID System in Backend Data Model
    """

    def test_segment_data_has_id_field(self):
        """Test that SegmentData model has an id field (CRIT-002 fix)."""
        from vltk.api.models import SegmentData

        # Create segment without explicit ID - should auto-generate
        seg = SegmentData(start=0.0, end=1.0)
        assert hasattr(seg, "id")
        assert seg.id is not None
        assert len(seg.id) == 36  # UUID format

        # Create segment with explicit ID
        seg2 = SegmentData(start=0.0, end=1.0, id="custom-id-123")
        assert seg2.id == "custom-id-123"

    def test_segment_data_id_is_unique(self):
        """Test that auto-generated IDs are unique."""
        from vltk.api.models import SegmentData

        seg1 = SegmentData(start=0.0, end=1.0)
        seg2 = SegmentData(start=0.0, end=1.0)
        assert seg1.id != seg2.id

    def test_create_session_empty(self, client):
        """Test creating an empty editing session."""
        response = client.post("/api/segments/session")

        assert response.status_code == 200
        data = response.json()

        assert "session_id" in data
        assert "created_at" in data
        assert data["segment_count"] == 0
        assert data["source_path"] is None
        assert data["video_path"] is None

    def test_create_session_with_initial_segments(self, client):
        """Test creating a session with initial segments."""
        segments = [
            {"start": 0.0, "end": 1.0, "label": "HELLO", "tier": "Gloss"},
            {"start": 1.5, "end": 2.5, "label": "WORLD", "tier": "Gloss"},
        ]

        response = client.post(
            "/api/segments/session",
            json={"segments": segments},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["segment_count"] == 2
        session_id = data["session_id"]

        # Verify segments were stored
        get_response = client.get(f"/api/segments/session/{session_id}")
        assert get_response.status_code == 200
        session_data = get_response.json()
        assert len(session_data["segments"]) == 2

    def test_create_session_from_elan_file(self, client, sample_elan_file):
        """Test creating a session by loading from an ELAN file."""
        response = client.post(
            "/api/segments/session",
            json={"source_path": str(sample_elan_file)},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["segment_count"] == 4  # sample_elan_file has 4 segments
        assert data["source_path"] == str(sample_elan_file)

    def test_get_session_segments(self, client):
        """Test getting all segments from a session."""
        # Create a session with segments
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]

        # Get segments
        response = client.get(f"/api/segments/session/{session_id}")

        assert response.status_code == 200
        data = response.json()

        assert data["session_id"] == session_id
        assert data["count"] == 1
        assert data["is_dirty"] is False
        assert "modified_at" in data
        assert len(data["segments"]) == 1
        assert data["segments"][0]["label"] == "TEST"
        # Verify segment has ID
        assert "id" in data["segments"][0]

    def test_get_session_not_found(self, client):
        """Test getting a non-existent session returns 404."""
        response = client.get("/api/segments/session/nonexistent-session-id")
        assert response.status_code == 404

    def test_update_segment_boundaries(self, client):
        """Test updating segment start/end times (CRIT-001 fix)."""
        # Create session with segment
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]

        # Get segment ID
        get_response = client.get(f"/api/segments/session/{session_id}")
        segment_id = get_response.json()["segments"][0]["id"]

        # Update boundaries
        response = client.patch(
            f"/api/segments/session/{session_id}/{segment_id}",
            json={"start": 0.5, "end": 1.5},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["success"] is True
        assert data["segment"]["start"] == 0.5
        assert data["segment"]["end"] == 1.5
        assert data["segment"]["id"] == segment_id  # ID preserved

        # Verify session is marked dirty
        verify_response = client.get(f"/api/segments/session/{session_id}")
        assert verify_response.json()["is_dirty"] is True

    def test_update_segment_label(self, client):
        """Test updating segment label."""
        # Create session with segment
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "OLD_LABEL", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]
        segment_id = client.get(f"/api/segments/session/{session_id}").json()["segments"][0]["id"]

        # Update label only
        response = client.patch(
            f"/api/segments/session/{session_id}/{segment_id}",
            json={"label": "NEW_LABEL"},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["success"] is True
        assert data["segment"]["label"] == "NEW_LABEL"
        # Other fields preserved
        assert data["segment"]["start"] == 0.0
        assert data["segment"]["end"] == 1.0

    def test_update_segment_invalid_timing(self, client):
        """Test updating segment with invalid timing returns error."""
        # Create session with segment
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]
        segment_id = client.get(f"/api/segments/session/{session_id}").json()["segments"][0]["id"]

        # Try to set end before start
        response = client.patch(
            f"/api/segments/session/{session_id}/{segment_id}",
            json={"start": 2.0, "end": 1.0},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
        assert "error" in data
        assert data["error"] is not None

    def test_update_segment_not_found(self, client):
        """Test updating a non-existent segment returns 404."""
        # Create empty session
        create_response = client.post("/api/segments/session")
        session_id = create_response.json()["session_id"]

        response = client.patch(
            f"/api/segments/session/{session_id}/nonexistent-segment-id",
            json={"label": "NEW"},
        )

        assert response.status_code == 404

    def test_delete_segment(self, client):
        """Test deleting a segment from a session (CRIT-001 fix)."""
        # Create session with two segments
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "FIRST", "tier": "Gloss"},
                    {"start": 1.5, "end": 2.5, "label": "SECOND", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]

        # Get first segment ID
        segments = client.get(f"/api/segments/session/{session_id}").json()["segments"]
        segment_id = segments[0]["id"]

        # Delete segment
        response = client.delete(f"/api/segments/session/{session_id}/{segment_id}")

        assert response.status_code == 200
        data = response.json()

        assert data["success"] is True
        assert data["deleted_id"] == segment_id
        assert data["remaining_count"] == 1

        # Verify segment was removed
        verify_response = client.get(f"/api/segments/session/{session_id}")
        remaining_segments = verify_response.json()["segments"]
        assert len(remaining_segments) == 1
        assert remaining_segments[0]["label"] == "SECOND"

    def test_delete_segment_not_found(self, client):
        """Test deleting a non-existent segment returns 404."""
        create_response = client.post("/api/segments/session")
        session_id = create_response.json()["session_id"]

        response = client.delete(f"/api/segments/session/{session_id}/nonexistent-id")
        assert response.status_code == 404

    def test_add_segment_to_session(self, client):
        """Test adding a new segment to an existing session."""
        # Create empty session
        create_response = client.post("/api/segments/session")
        session_id = create_response.json()["session_id"]

        # Add a segment
        response = client.post(
            f"/api/segments/session/{session_id}/add",
            json={
                "start": 0.0,
                "end": 1.0,
                "label": "NEW_SEGMENT",
                "tier": "Gloss",
                "confidence": 0.95,
            },
        )

        assert response.status_code == 200
        data = response.json()

        assert data["success"] is True
        assert data["total_count"] == 1
        assert data["segment"]["label"] == "NEW_SEGMENT"
        assert data["segment"]["confidence"] == 0.95
        assert "id" in data["segment"]

    def test_add_segment_invalid_timing(self, client):
        """Test adding a segment with invalid timing is rejected."""
        create_response = client.post("/api/segments/session")
        session_id = create_response.json()["session_id"]

        # End before start
        response = client.post(
            f"/api/segments/session/{session_id}/add",
            json={
                "start": 2.0,
                "end": 1.0,
                "label": "INVALID",
            },
        )

        assert response.status_code == 422  # Validation error

    def test_add_segment_session_not_found(self, client):
        """Test adding a segment to non-existent session returns 404."""
        response = client.post(
            "/api/segments/session/nonexistent-session/add",
            json={
                "start": 0.0,
                "end": 1.0,
                "label": "TEST",
            },
        )

        assert response.status_code == 404

    def test_list_sessions(self, client):
        """Test listing all active editing sessions."""
        # Create a few sessions
        client.post("/api/segments/session")
        client.post("/api/segments/session")

        response = client.get("/api/segments/session")

        assert response.status_code == 200
        data = response.json()

        assert "sessions" in data
        assert "total" in data
        assert data["total"] >= 2
        assert len(data["sessions"]) >= 2

    def test_delete_session(self, client):
        """Test deleting an editing session."""
        # Create a session
        create_response = client.post("/api/segments/session")
        session_id = create_response.json()["session_id"]

        # Delete it
        response = client.delete(f"/api/segments/session/{session_id}")

        assert response.status_code == 200
        data = response.json()

        assert data["success"] is True
        assert data["session_id"] == session_id

        # Verify it's gone
        get_response = client.get(f"/api/segments/session/{session_id}")
        assert get_response.status_code == 404

    def test_delete_session_not_found(self, client):
        """Test deleting a non-existent session returns 404."""
        response = client.delete("/api/segments/session/nonexistent-id")
        assert response.status_code == 404

    def test_session_edit_workflow(self, client, sample_elan_file):
        """Test a complete editing workflow: load, edit, add, delete."""
        # 1. Create session from ELAN file
        create_response = client.post(
            "/api/segments/session",
            json={"source_path": str(sample_elan_file)},
        )
        assert create_response.status_code == 200
        session_id = create_response.json()["session_id"]
        initial_count = create_response.json()["segment_count"]

        # 2. Get segments and pick one to edit
        segments_response = client.get(f"/api/segments/session/{session_id}")
        segments = segments_response.json()["segments"]
        edit_segment_id = segments[0]["id"]

        # 3. Update the segment
        update_response = client.patch(
            f"/api/segments/session/{session_id}/{edit_segment_id}",
            json={"label": "EDITED_LABEL", "end": 1.5},
        )
        assert update_response.status_code == 200
        assert update_response.json()["success"] is True

        # 4. Add a new segment
        add_response = client.post(
            f"/api/segments/session/{session_id}/add",
            json={"start": 10.0, "end": 11.0, "label": "NEW_SIGN", "tier": "Gloss"},
        )
        assert add_response.status_code == 200
        new_segment_id = add_response.json()["segment"]["id"]

        # 5. Delete another segment
        delete_segment_id = segments[1]["id"]
        delete_response = client.delete(f"/api/segments/session/{session_id}/{delete_segment_id}")
        assert delete_response.status_code == 200

        # 6. Verify final state
        final_response = client.get(f"/api/segments/session/{session_id}")
        final_data = final_response.json()

        assert final_data["is_dirty"] is True
        # Count: initial - 1 deleted + 1 added = initial
        assert final_data["count"] == initial_count

        # Verify edit was applied
        edited_seg = next(s for s in final_data["segments"] if s["id"] == edit_segment_id)
        assert edited_seg["label"] == "EDITED_LABEL"
        assert edited_seg["end"] == 1.5

        # Verify new segment exists
        new_seg = next(s for s in final_data["segments"] if s["id"] == new_segment_id)
        assert new_seg["label"] == "NEW_SIGN"

        # 7. Clean up
        client.delete(f"/api/segments/session/{session_id}")

    def test_update_segment_request_model_validation(self):
        """Test UpdateSegmentRequest model requires at least one field."""
        from pydantic import ValidationError

        from vltk.api.models import UpdateSegmentRequest

        # Empty update should fail
        with pytest.raises(ValidationError):
            UpdateSegmentRequest()

        # Single field update should succeed
        req = UpdateSegmentRequest(label="NEW")
        assert req.label == "NEW"

    def test_segment_edit_session_model(self):
        """Test SegmentEditSession model structure."""
        from vltk.api.models import SegmentData, SegmentEditSession

        session = SegmentEditSession()

        assert hasattr(session, "session_id")
        assert hasattr(session, "created_at")
        assert hasattr(session, "modified_at")
        assert hasattr(session, "segments")
        assert hasattr(session, "is_dirty")
        assert hasattr(session, "source_path")
        assert hasattr(session, "video_path")

        # Default values
        assert session.is_dirty is False
        assert session.segments == []
        assert session.source_path is None

    def test_concurrent_session_access(self, client):
        """Test concurrent access to the same session."""
        import concurrent.futures

        # Create a session
        create_response = client.post(
            "/api/segments/session",
            json={
                "segments": [
                    {"start": 0.0, "end": 1.0, "label": "TEST", "tier": "Gloss"},
                ]
            },
        )
        session_id = create_response.json()["session_id"]
        segment_id = client.get(f"/api/segments/session/{session_id}").json()["segments"][0]["id"]

        def read_session():
            response = client.get(f"/api/segments/session/{session_id}")
            return response.status_code

        def update_segment():
            response = client.patch(
                f"/api/segments/session/{session_id}/{segment_id}",
                json={"label": "UPDATED"},
            )
            return response.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            read_futures = [executor.submit(read_session) for _ in range(5)]
            update_futures = [executor.submit(update_segment) for _ in range(5)]

            all_futures = read_futures + update_futures
            results = [f.result() for f in all_futures]

        # All operations should succeed (200)
        assert all(status == 200 for status in results)

        # Clean up
        client.delete(f"/api/segments/session/{session_id}")


# ============================================================================
# Session Batch & Round-Trip Tests
# ============================================================================


class TestSessionBatch:
    """Tests for batch operations and ELAN round-trip endpoints."""

    def _create_session(self, client, segments=None, source_path=None):
        """Helper: create a session and return session_id."""
        body = {}
        if segments:
            body["segments"] = segments
        if source_path:
            body["source_path"] = source_path
        resp = client.post("/api/segments/session", json=body or None)
        assert resp.status_code == 200
        return resp.json()["session_id"]

    # ---- batch endpoint ----

    def test_batch_create(self, client):
        """Batch create adds segments."""
        sid = self._create_session(client)
        resp = client.post(
            f"/api/segments/session/{sid}/batch",
            json={
                "operations": [
                    {
                        "op": "create",
                        "data": {
                            "start": 0.0,
                            "end": 1.0,
                            "label": "A",
                            "tier": "T",
                        },
                    },
                    {
                        "op": "create",
                        "data": {
                            "start": 1.0,
                            "end": 2.0,
                            "label": "B",
                            "tier": "T",
                        },
                    },
                ]
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["applied"] == 2
        assert data["segment_count"] == 2
        client.delete(f"/api/segments/session/{sid}")

    def test_batch_update_delete(self, client):
        """Batch update + delete in one request."""
        segs = [
            {"start": 0.0, "end": 1.0, "label": "X", "tier": "T"},
            {"start": 1.0, "end": 2.0, "label": "Y", "tier": "T"},
        ]
        sid = self._create_session(client, segments=segs)

        # Get segment IDs
        get = client.get(f"/api/segments/session/{sid}")
        seg_ids = [s["id"] for s in get.json()["segments"]]

        resp = client.post(
            f"/api/segments/session/{sid}/batch",
            json={
                "operations": [
                    {
                        "op": "update",
                        "segment_id": seg_ids[0],
                        "updates": {"label": "UPDATED"},
                    },
                    {"op": "delete", "segment_id": seg_ids[1]},
                ]
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["applied"] == 2
        assert data["segment_count"] == 1

        # Verify update took effect
        get2 = client.get(f"/api/segments/session/{sid}")
        remaining = get2.json()["segments"]
        assert len(remaining) == 1
        assert remaining[0]["label"] == "UPDATED"
        client.delete(f"/api/segments/session/{sid}")

    def test_batch_empty_operations(self, client):
        """Empty operations list returns 400."""
        sid = self._create_session(client)
        resp = client.post(
            f"/api/segments/session/{sid}/batch",
            json={"operations": []},
        )
        assert resp.status_code == 400
        client.delete(f"/api/segments/session/{sid}")

    def test_batch_session_not_found(self, client):
        """Batch on non-existent session returns 404."""
        resp = client.post(
            "/api/segments/session/nonexistent/batch",
            json={
                "operations": [
                    {
                        "op": "create",
                        "data": {
                            "start": 0.0,
                            "end": 1.0,
                            "label": "X",
                            "tier": "T",
                        },
                    }
                ]
            },
        )
        assert resp.status_code == 404

    def test_batch_invalid_op(self, client):
        """Invalid operation reports error but doesn't crash."""
        sid = self._create_session(client)
        resp = client.post(
            f"/api/segments/session/{sid}/batch",
            json={
                "operations": [
                    {
                        "op": "create",
                        "data": {
                            "start": 0.0,
                            "end": 1.0,
                            "label": "OK",
                            "tier": "T",
                        },
                    },
                    {"op": "update"},  # missing segment_id
                ]
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["applied"] == 1
        assert len(data["errors"]) == 1
        client.delete(f"/api/segments/session/{sid}")

    # ---- save / save-as endpoints ----

    def test_save_to_source(self, client, sample_elan_file):
        """Save session back to its source .eaf file."""
        sid = self._create_session(
            client, source_path=str(sample_elan_file)
        )

        # Modify a segment
        get = client.get(f"/api/segments/session/{sid}")
        seg_id = get.json()["segments"][0]["id"]
        client.patch(
            f"/api/segments/session/{sid}/{seg_id}",
            json={"label": "CHANGED"},
        )

        # Save
        resp = client.post(
            f"/api/segments/session/{sid}/save"
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["path"] == str(sample_elan_file)

        # Verify the file was updated
        from vltk.io.elan_roundtrip import ElanDocument

        doc = ElanDocument.open(sample_elan_file)
        segs = doc.get_segments()
        # At least one segment should have the new label
        labels = [s.label for s in segs]
        assert "CHANGED" in labels
        client.delete(f"/api/segments/session/{sid}")

    def test_save_no_source(self, client):
        """Save without source_path returns 400."""
        sid = self._create_session(
            client,
            segments=[
                {
                    "start": 0.0,
                    "end": 1.0,
                    "label": "X",
                    "tier": "T",
                }
            ],
        )
        resp = client.post(
            f"/api/segments/session/{sid}/save"
        )
        assert resp.status_code == 400
        client.delete(f"/api/segments/session/{sid}")

    def test_save_as(self, client, temp_dir):
        """Save-as writes to a new path."""
        sid = self._create_session(
            client,
            segments=[
                {
                    "start": 0.0,
                    "end": 1.0,
                    "label": "NEW",
                    "tier": "Gloss",
                }
            ],
        )

        out = temp_dir / "save_as_test.eaf"
        resp = client.post(
            f"/api/segments/session/{sid}/save-as",
            json={"path": str(out)},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert Path(data["path"]).exists()

        # Verify content
        from vltk.io.elan_roundtrip import ElanDocument

        doc = ElanDocument.open(data["path"])
        segs = doc.get_segments()
        assert len(segs) == 1
        assert segs[0].label == "NEW"
        client.delete(f"/api/segments/session/{sid}")

    def test_save_as_from_source(
        self, client, sample_elan_file, temp_dir
    ):
        """Save-as from source preserves original metadata."""
        sid = self._create_session(
            client, source_path=str(sample_elan_file)
        )
        out = temp_dir / "copy.eaf"
        resp = client.post(
            f"/api/segments/session/{sid}/save-as",
            json={"path": str(out)},
        )
        assert resp.status_code == 200
        assert Path(resp.json()["path"]).exists()
        client.delete(f"/api/segments/session/{sid}")

    # ---- conflict detection ----

    def test_conflict_no_conflict(
        self, client, sample_elan_file
    ):
        """No conflict right after session creation."""
        sid = self._create_session(
            client, source_path=str(sample_elan_file)
        )
        resp = client.get(
            f"/api/segments/session/{sid}/conflict"
        )
        assert resp.status_code == 200
        assert resp.json()["has_conflict"] is False
        client.delete(f"/api/segments/session/{sid}")

    def test_conflict_after_external_edit(
        self, client, sample_elan_file
    ):
        """Conflict detected after file is externally modified."""
        import time

        sid = self._create_session(
            client, source_path=str(sample_elan_file)
        )
        # Modify the file externally
        time.sleep(0.05)
        sample_elan_file.write_text(
            sample_elan_file.read_text().replace(
                "HELLO", "MODIFIED"
            )
        )
        resp = client.get(
            f"/api/segments/session/{sid}/conflict"
        )
        assert resp.status_code == 200
        assert resp.json()["has_conflict"] is True
        client.delete(f"/api/segments/session/{sid}")

    def test_conflict_no_source(self, client):
        """No conflict when session has no source path."""
        sid = self._create_session(client)
        resp = client.get(
            f"/api/segments/session/{sid}/conflict"
        )
        assert resp.status_code == 200
        assert resp.json()["has_conflict"] is False
        client.delete(f"/api/segments/session/{sid}")

    def test_conflict_session_not_found(self, client):
        """Conflict check on missing session returns 404."""
        resp = client.get(
            "/api/segments/session/nonexistent/conflict"
        )
        assert resp.status_code == 404

    # ---- tier management ----

    def test_create_tier(self, client):
        """Create a new tier in session."""
        sid = self._create_session(client)
        resp = client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "NewTier"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "NewTier"
        assert data["segment_count"] == 0
        client.delete(f"/api/segments/session/{sid}")

    def test_create_duplicate_tier(self, client):
        """Creating a duplicate tier returns 409."""
        sid = self._create_session(client)
        client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "T"},
        )
        resp = client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "T"},
        )
        assert resp.status_code == 409
        client.delete(f"/api/segments/session/{sid}")

    def test_rename_tier(self, client):
        """Rename a tier and verify segments are updated."""
        segs = [
            {"start": 0.0, "end": 1.0, "label": "A", "tier": "Old"},
        ]
        sid = self._create_session(client, segments=segs)
        # Ensure tier is tracked
        client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "Old"},
        )

        resp = client.patch(
            f"/api/segments/session/{sid}/tiers/Old",
            json={"name": "New"},
        )
        assert resp.status_code == 200
        assert resp.json()["name"] == "New"

        # Verify segments moved to new tier
        get = client.get(f"/api/segments/session/{sid}")
        assert get.json()["segments"][0]["tier"] == "New"
        client.delete(f"/api/segments/session/{sid}")

    def test_rename_tier_not_found(self, client):
        """Rename missing tier returns 404."""
        sid = self._create_session(client)
        resp = client.patch(
            f"/api/segments/session/{sid}/tiers/NoSuch",
            json={"name": "X"},
        )
        assert resp.status_code == 404
        client.delete(f"/api/segments/session/{sid}")

    def test_delete_tier(self, client):
        """Delete a tier removes it and its segments."""
        segs = [
            {"start": 0.0, "end": 1.0, "label": "A", "tier": "Keep"},
            {"start": 1.0, "end": 2.0, "label": "B", "tier": "Remove"},
        ]
        sid = self._create_session(client, segments=segs)
        client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "Keep"},
        )
        client.post(
            f"/api/segments/session/{sid}/tiers",
            json={"name": "Remove"},
        )

        resp = client.delete(
            f"/api/segments/session/{sid}/tiers/Remove"
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["segments_removed"] == 1

        # Verify only Keep segments remain
        get = client.get(f"/api/segments/session/{sid}")
        remaining = get.json()["segments"]
        assert len(remaining) == 1
        assert remaining[0]["tier"] == "Keep"
        client.delete(f"/api/segments/session/{sid}")

    def test_delete_tier_not_found(self, client):
        """Delete missing tier returns 404."""
        sid = self._create_session(client)
        resp = client.delete(
            f"/api/segments/session/{sid}/tiers/NoSuch"
        )
        assert resp.status_code == 404
        client.delete(f"/api/segments/session/{sid}")

    def test_annotation_id_field(self):
        """SegmentData model supports annotation_id field."""
        from vltk.api.models import SegmentData

        seg = SegmentData(
            start=0.0,
            end=1.0,
            annotation_id="a42",
        )
        assert seg.annotation_id == "a42"

        seg2 = SegmentData(start=0.0, end=1.0)
        assert seg2.annotation_id is None

    def test_session_stores_mtime_and_tiers(
        self, client, sample_elan_file
    ):
        """Session created from source stores file_mtime and tiers."""
        sid = self._create_session(
            client, source_path=str(sample_elan_file)
        )
        # Verify through conflict endpoint (mtime is stored)
        resp = client.get(
            f"/api/segments/session/{sid}/conflict"
        )
        data = resp.json()
        assert data["has_conflict"] is False
        assert data["session_mtime"] is not None
        client.delete(f"/api/segments/session/{sid}")
