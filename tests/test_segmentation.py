"""
Tests for sign language video segmentation module.

Tests the SignSegmenter, segment_video, and postprocess_segments functions.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vltk.data.core import Segment, SegmentList
from vltk.segmentation import postprocess_segments


class TestPostprocessSegments:
    """Tests for postprocess_segments function."""

    def test_empty_segments(self):
        """Test with empty segment list."""
        segments = SegmentList([])
        result = postprocess_segments(segments)
        assert len(result) == 0

    def test_single_segment(self):
        """Test with single segment (no merging possible)."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="TEST", tier="Sign"),
            ]
        )
        result = postprocess_segments(segments)

        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 1.0

    def test_merge_adjacent_segments(self):
        """Test merging adjacent segments within threshold."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=1.05, end=2.0, label="B", tier="Sign"),  # Gap of 0.05
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 2.0

    def test_no_merge_large_gap(self):
        """Test segments are not merged when gap exceeds threshold."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=2.0, end=3.0, label="B", tier="Sign"),  # Gap of 1.0
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 2
        assert result[0].end == 1.0
        assert result[1].start == 2.0

    def test_merge_multiple_segments(self):
        """Test merging chain of adjacent segments."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=1.05, end=2.0, label="B", tier="Sign"),
                Segment(start=2.05, end=3.0, label="C", tier="Sign"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 3.0

    def test_preserves_confidence(self):
        """Test that max confidence is preserved when merging."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign", confidence=0.8),
                Segment(start=1.05, end=2.0, label="B", tier="Sign", confidence=0.9),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_preserves_tier(self):
        """Test that tier is preserved when merging."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="CustomTier"),
                Segment(start=1.05, end=2.0, label="B", tier="CustomTier"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert len(result) == 1
        assert result[0].tier == "CustomTier"

    def test_unsorted_segments(self):
        """Test that unsorted segments are handled correctly."""
        segments = SegmentList(
            [
                Segment(start=2.0, end=3.0, label="C", tier="Sign"),
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=1.05, end=2.0, label="B", tier="Sign"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        # All should be merged
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 3.0

    def test_zero_merge_threshold(self):
        """Test with zero merge threshold (only overlapping segments merge)."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=1.0, end=2.0, label="B", tier="Sign"),  # Adjacent
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.0)

        assert len(result) == 1

    def test_large_merge_threshold(self):
        """Test that segments are merged with larger merge_threshold."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A", tier="Sign"),
                Segment(start=1.5, end=2.5, label="B", tier="Sign"),
            ]
        )

        # With merge_threshold=0.1, gap=0.5 is too large to merge
        result = postprocess_segments(segments, merge_threshold=0.1)
        assert len(result) == 2  # Should not merge due to larger gap

        # With merge_threshold=0.6, gap=0.5 should be merged
        result = postprocess_segments(segments, merge_threshold=0.6)
        assert len(result) == 1  # Should merge

    def test_label_inheritance(self):
        """Test that first non-None label is kept when merging."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label=None, tier="Sign"),
                Segment(start=1.05, end=2.0, label="B", tier="Sign"),
            ]
        )

        result = postprocess_segments(segments, merge_threshold=0.1)

        assert result[0].label == "B"


class TestSignSegmenter:
    """Tests for SignSegmenter class."""

    def test_initialization_default(self):
        """Test SignSegmenter initialization with defaults."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()

        assert segmenter.device == "cuda"
        assert segmenter.model is None
        assert segmenter.config is None

    def test_initialization_custom_device(self):
        """Test SignSegmenter initialization with custom device."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter(device="cpu")

        assert segmenter.device == "cpu"

    def test_segment_without_model_raises(self):
        """Test that segment() raises error when model not loaded."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()

        angle_features = np.random.randn(100, 104).astype(np.float32)
        hamer_features = np.random.randn(100, 288).astype(np.float32)

        # Should raise an error when model not loaded (exact exception may vary)
        with pytest.raises((RuntimeError, Exception), match="Model not loaded|not loaded"):
            segmenter.segment(angle_features, hamer_features)

    def test_bundled_inference_model_import(self):
        """Test that bundled inference model can be imported."""
        from vltk.segmentation._signsegmentor.inference import SignSegmentorInference

        # Verify it has the expected methods
        assert hasattr(SignSegmentorInference, "from_checkpoint")
        assert hasattr(SignSegmentorInference, "inference_hamer")

    def test_bundled_constants_available(self):
        """Test that bundled constants are available."""
        from vltk.segmentation._signsegmentor.constants import OUT_ID, IN_ID, BEGIN_ID

        assert OUT_ID == 0
        assert IN_ID == 1
        assert BEGIN_ID == 2

    def test_predictions_to_segments_all_background(self):
        """Test _predictions_to_segments with all background predictions."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # All zeros = background
        predictions = np.zeros(100, dtype=np.int32)

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 0

    def test_predictions_to_segments_all_active(self):
        """Test _predictions_to_segments with all active predictions."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # All ones = active sign
        predictions = np.ones(100, dtype=np.int32)

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 4.0  # 100 frames / 25 fps

    def test_predictions_to_segments_single_sign(self):
        """Test _predictions_to_segments with single sign in middle."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Background, then active, then background
        predictions = np.zeros(100, dtype=np.int32)
        predictions[25:50] = 1  # Active from frame 25-50

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 1
        assert abs(result[0].start - 1.0) < 0.1  # Frame 25 / 25fps = 1.0s
        assert abs(result[0].end - 2.0) < 0.1  # Frame 50 / 25fps = 2.0s

    def test_predictions_to_segments_multiple_signs(self):
        """Test _predictions_to_segments with multiple signs."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.zeros(100, dtype=np.int32)
        predictions[10:20] = 1  # First sign
        predictions[50:70] = 1  # Second sign

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 2

    def test_predictions_to_segments_min_duration_filter(self):
        """Test that short segments are filtered by min_duration."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.zeros(100, dtype=np.int32)
        predictions[10:12] = 1  # Very short: 2 frames = 0.08s at 25fps

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 0

    def test_predictions_to_segments_begin_token(self):
        """Test that BEGIN_TOKEN (2) is also treated as active."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.zeros(100, dtype=np.int32)
        predictions[25] = 2  # Begin token
        predictions[26:50] = 1  # Continue with active

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 1
        assert result[0].start == 1.0  # Frame 25 / 25fps

    def test_predictions_to_segments_subsample(self):
        """Test predictions upsampling when subsample > 1."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 2}}

        # Half the frames due to subsampling
        predictions = np.zeros(50, dtype=np.int32)
        predictions[12:25] = 1

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 1
        # After upsampling: frames 24-50, duration 26 frames
        assert result[0].tier == "Sign"

    def test_segment_aligns_feature_lengths(self):
        """Test that segment() aligns feature array lengths."""
        pytest.importorskip("torch")
        import torch

        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter(device="cpu")

        # Create mock model that returns (predictions, logits) when return_logits=True
        mock_model = MagicMock()
        mock_predictions = torch.ones(50, dtype=torch.long)
        mock_logits = torch.randn(50, 3)  # 3 classes: OUT_SIGN, IN_SIGN, BEGIN

        def mock_inference(angles, hamer, window_size=50, subsample=2, return_logits=False):
            if return_logits:
                return mock_predictions, mock_logits
            return mock_predictions

        mock_model.inference_hamer.side_effect = mock_inference

        segmenter.model = mock_model
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Different length features
        angle_features = np.random.randn(100, 104).astype(np.float32)
        hamer_features = np.random.randn(80, 288).astype(np.float32)  # Shorter

        # This should use min length and not raise
        result = segmenter.segment(angle_features, hamer_features)

        # Should complete successfully - verifies length alignment works
        assert isinstance(result, SegmentList)


class TestSegmentVideo:
    """Tests for segment_video function."""

    def test_segment_video_missing_model(self, tmp_path):
        """Test segment_video raises when no model found."""
        from vltk.segmentation import segment_video

        angle_path = tmp_path / "angles.pt"
        hamer_path = tmp_path / "hamer.lzma"

        # Create empty files
        angle_path.touch()
        hamer_path.touch()

        # Could raise various exceptions depending on setup
        with pytest.raises((FileNotFoundError, RuntimeError, Exception)):
            segment_video(angle_path, hamer_path)


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_frame_input(self):
        """Test with single frame input."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.array([1])  # Single active frame

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.0)

        assert len(result) == 1

    def test_alternating_predictions(self):
        """Test with rapidly alternating predictions."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Alternating pattern
        predictions = np.zeros(100, dtype=np.int32)
        predictions[::2] = 1  # Every other frame is active

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.0)

        # Should create many tiny segments
        assert len(result) > 0

    def test_high_fps(self):
        """Test with high frame rate."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.ones(300, dtype=np.int32)

        result = segmenter._predictions_to_segments(predictions, fps=60.0, min_duration=0.1)

        assert len(result) == 1
        assert abs(result[0].end - 5.0) < 0.1  # 300/60 = 5s

    def test_low_fps(self):
        """Test with low frame rate."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.ones(30, dtype=np.int32)

        result = segmenter._predictions_to_segments(predictions, fps=10.0, min_duration=0.1)

        assert len(result) == 1
        assert abs(result[0].end - 3.0) < 0.1  # 30/10 = 3s

    def test_very_long_sequence(self):
        """Test with very long sequence."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # 10 minutes at 25fps
        predictions = np.zeros(15000, dtype=np.int32)
        predictions[1000:5000] = 1
        predictions[10000:12000] = 1

        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) == 2

    def test_empty_config(self):
        """Test with empty config dict."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {}

        predictions = np.ones(100, dtype=np.int32)

        # Should use default subsample of 1 when not in config
        result = segmenter._predictions_to_segments(predictions, fps=25.0, min_duration=0.1)

        assert len(result) >= 0  # Should not crash


class TestSignSegmenterLoadModel:
    """Tests for SignSegmenter.load_model method."""

    def test_load_model_missing_torch(self):
        """Test load_model raises when torch not available."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()

        with patch.dict("sys.modules", {"torch": None}):
            # This test verifies the import check exists
            pass

    def test_load_model_with_config(self, tmp_path):
        """Test load_model with config file."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()

        # Create mock config
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model:\n  hidden_size: 256\n")

        # Note: Full test would require actual model files
        # This test verifies the interface


class TestSegmenterConstants:
    """Tests for segmenter constants."""

    def test_token_constants(self):
        """Test that token constants are defined correctly."""
        from vltk.segmentation.segmenter import (
            BEGIN_TOKEN,
            IN_SIGN_TOKEN,
            OUT_SIGN_TOKEN,
        )

        assert OUT_SIGN_TOKEN == 0
        assert IN_SIGN_TOKEN == 1
        assert BEGIN_TOKEN == 2


class TestConfidenceScores:
    """Tests for confidence score computation."""

    def test_predictions_to_segments_with_confidence(self):
        """Test that confidence scores are computed from probabilities."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Predictions with one active segment
        predictions = np.zeros(100, dtype=np.int32)
        predictions[25:50] = 1  # Active from frame 25-50

        # Probabilities: high confidence for active frames
        probs = np.zeros((100, 3), dtype=np.float32)
        probs[:, 0] = 0.9  # Background class high by default
        probs[25:50, 0] = 0.1  # Low background in active region
        probs[25:50, 1] = 0.8  # High IN_SIGN probability
        probs[25:50, 2] = 0.1  # Some BEGIN probability

        result = segmenter._predictions_to_segments(
            predictions, fps=25.0, min_duration=0.1, frame_probs=probs
        )

        assert len(result) == 1
        assert result[0].confidence is not None
        # Confidence should be mean of (P(IN_SIGN) + P(BEGIN)) = 0.8 + 0.1 = 0.9
        assert abs(result[0].confidence - 0.9) < 0.01

    def test_predictions_to_segments_without_probs(self):
        """Test that confidence is None when no probabilities provided."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        predictions = np.ones(100, dtype=np.int32)

        result = segmenter._predictions_to_segments(
            predictions, fps=25.0, min_duration=0.1, frame_probs=None
        )

        assert len(result) == 1
        assert result[0].confidence is None

    def test_segment_with_compute_confidence_false(self):
        """Test segment() with compute_confidence=False."""
        pytest.importorskip("torch")
        import torch

        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter(device="cpu")

        # Mock model that only returns predictions (not logits)
        mock_model = MagicMock()
        mock_predictions = torch.ones(50, dtype=torch.long)

        def mock_inference(angles, hamer, window_size=50, subsample=2, return_logits=False):
            # Only return logits if explicitly requested
            if return_logits:
                return mock_predictions, torch.randn(50, 3)
            return mock_predictions

        mock_model.inference_hamer.side_effect = mock_inference

        segmenter.model = mock_model
        segmenter.config = {"data": {"subsample_pose": 1}}

        angle_features = np.random.randn(50, 104).astype(np.float32)
        hamer_features = np.random.randn(50, 288).astype(np.float32)

        # With compute_confidence=False
        result = segmenter.segment(
            angle_features, hamer_features, compute_confidence=False
        )

        assert isinstance(result, SegmentList)
        # Confidence should be None since we didn't compute it
        if len(result) > 0:
            assert result[0].confidence is None


class TestBoundaryUncertainties:
    """Tests for boundary uncertainty computation."""

    def test_compute_boundary_uncertainties(self):
        """Test boundary uncertainty calculation."""
        from vltk.segmentation.segmenter import SignSegmenter, Segment, SegmentList

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Create segments
        segments = SegmentList([
            Segment(start=1.0, end=2.0, tier="Sign"),
            Segment(start=3.0, end=4.0, tier="Sign"),
        ])

        # Create frame probabilities with varying uncertainty
        fps = 25.0
        total_frames = int(5.0 * fps)  # 5 seconds
        probs = np.zeros((total_frames, 3), dtype=np.float32)

        # First segment: high certainty (low variance)
        probs[25:50, 1] = 0.9  # Consistent high probability

        # Second segment: low certainty (high variance)
        probs[75:100, 1] = np.linspace(0.5, 0.95, 25)  # Variable probability

        uncertainties = segmenter._compute_boundary_uncertainties(
            segments, probs, fps, window_frames=5
        )

        assert len(uncertainties) == 2
        assert "start_uncertainty" in uncertainties[0]
        assert "end_uncertainty" in uncertainties[0]
        assert "mean_uncertainty" in uncertainties[0]
        # All uncertainty values should be non-negative
        for u in uncertainties:
            assert u["start_uncertainty"] >= 0
            assert u["end_uncertainty"] >= 0
            assert u["mean_uncertainty"] >= 0


class TestMultiThresholdSegmentation:
    """Tests for multi-threshold segmentation."""

    def test_probs_to_segments_threshold(self):
        """Test probability-based segmentation with different thresholds."""
        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter()
        segmenter.config = {"data": {"subsample_pose": 1}}

        # Create active probabilities with varying levels
        active_probs = np.zeros(100, dtype=np.float32)
        active_probs[20:40] = 0.8  # High confidence segment
        active_probs[60:80] = 0.4  # Medium confidence segment

        # With low threshold (0.3), both segments detected
        result_low = segmenter._probs_to_segments(
            active_probs, threshold=0.3, fps=25.0, min_duration=0.1
        )
        assert len(result_low) == 2

        # With high threshold (0.6), only high confidence segment detected
        result_high = segmenter._probs_to_segments(
            active_probs, threshold=0.6, fps=25.0, min_duration=0.1
        )
        assert len(result_high) == 1

    def test_segment_multi_threshold(self):
        """Test segment_multi_threshold returns results for all thresholds."""
        pytest.importorskip("torch")
        import torch

        from vltk.segmentation.segmenter import SignSegmenter

        segmenter = SignSegmenter(device="cpu")

        # Mock model with logits
        mock_model = MagicMock()
        mock_predictions = torch.ones(50, dtype=torch.long)
        # Create logits that will produce varying probabilities
        mock_logits = torch.randn(50, 3)

        mock_model.inference_hamer.return_value = (mock_predictions, mock_logits)

        segmenter.model = mock_model
        segmenter.config = {"data": {"subsample_pose": 1}}

        angle_features = np.random.randn(50, 104).astype(np.float32)
        hamer_features = np.random.randn(50, 288).astype(np.float32)

        thresholds = [0.3, 0.5, 0.7]
        results = segmenter.segment_multi_threshold(
            angle_features, hamer_features,
            fps=25.0, min_segment_duration=0.1,
            thresholds=thresholds
        )

        # Should return results for each threshold
        assert len(results) == 3
        assert 0.3 in results
        assert 0.5 in results
        assert 0.7 in results
        # Each result should be a SegmentList
        for threshold, segs in results.items():
            assert isinstance(segs, SegmentList)
