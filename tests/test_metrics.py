"""Tests for metrics module."""

from vltk.data.core import Segment, SegmentList
from vltk.metrics.segmentation import (
    boundary_f1,
    frame_accuracy,
    segment_iou,
    segmentation_metrics,
)


class TestSegmentationMetrics:
    """Tests for segmentation metrics."""

    def test_perfect_segmentation(self):
        """Test metrics with perfect predictions."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0),
                Segment(start=2.0, end=3.0),
            ]
        )

        metrics = segmentation_metrics(segments, segments)

        assert metrics["boundary_precision"] == 1.0
        assert metrics["boundary_recall"] == 1.0
        assert metrics["boundary_f1"] == 1.0
        assert metrics["mean_iou"] == 1.0

    def test_no_overlap(self):
        """Test metrics with no overlap."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=2.0, end=3.0)])

        metrics = segmentation_metrics(predictions, references)

        assert metrics["mean_iou"] == 0.0

    def test_boundary_tolerance(self):
        """Test boundary metrics with tolerance."""
        predictions = SegmentList([Segment(start=0.0, end=1.05)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        # With default tolerance of 0.1, boundaries should match
        metrics = segmentation_metrics(predictions, references, tolerance_sec=0.1)

        assert metrics["boundary_precision"] == 1.0
        assert metrics["boundary_recall"] == 1.0

        # With stricter tolerance, boundaries should not match
        metrics_strict = segmentation_metrics(predictions, references, tolerance_sec=0.01)

        assert metrics_strict["boundary_precision"] < 1.0


class TestBoundaryF1:
    """Tests for boundary F1 score."""

    def test_perfect_boundaries(self):
        """Test F1 with perfect boundaries."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0),
                Segment(start=1.0, end=2.0),
            ]
        )

        f1 = boundary_f1(segments, segments)

        assert f1 == 1.0

    def test_partial_match(self):
        """Test F1 with partial boundary matches."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0),
                Segment(start=1.0, end=2.0),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.5),
                Segment(start=1.5, end=2.0),
            ]
        )

        f1 = boundary_f1(predictions, references, tolerance_sec=0.1)

        # Some boundaries match (0.0, 2.0), some don't (1.0 vs 1.5)
        assert 0.0 < f1 < 1.0


class TestSegmentIoU:
    """Tests for segment IoU computation."""

    def test_full_overlap(self):
        """Test IoU with full overlap."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        iou = segment_iou(predictions, references)

        assert iou == 1.0

    def test_partial_overlap(self):
        """Test IoU with partial overlap."""
        predictions = SegmentList([Segment(start=0.0, end=2.0)])
        references = SegmentList([Segment(start=1.0, end=3.0)])

        iou = segment_iou(predictions, references)

        # Intersection: 1.0-2.0 = 1.0
        # Union: 0.0-3.0 = 3.0
        # IoU = 1/3
        assert abs(iou - 1 / 3) < 0.01

    def test_multiple_segments(self):
        """Test IoU with multiple segments."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0),
                Segment(start=2.0, end=3.0),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0),  # Perfect match
                Segment(start=2.5, end=3.5),  # 50% overlap
            ]
        )

        iou = segment_iou(predictions, references)

        # Average of 1.0 and partial overlap
        assert 0.5 < iou < 1.0

    def test_empty_segments(self):
        """Test IoU with empty input."""
        empty = SegmentList([])
        non_empty = SegmentList([Segment(start=0.0, end=1.0)])

        assert segment_iou(empty, non_empty) == 0.0
        assert segment_iou(non_empty, empty) == 0.0
        assert segment_iou(empty, empty) == 0.0


class TestFrameAccuracy:
    """Tests for frame-level accuracy."""

    def test_perfect_accuracy(self):
        """Test accuracy with perfect predictions."""
        segments = SegmentList([Segment(start=0.0, end=1.0)])

        acc = frame_accuracy(segments, segments, fps=25.0, total_frames=50)

        assert acc == 1.0

    def test_zero_accuracy(self):
        """Test accuracy with inverted predictions."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=1.0, end=2.0)])

        acc = frame_accuracy(predictions, references, fps=25.0, total_frames=50)

        # No overlap: all frames are wrong
        assert acc == 0.0

    def test_half_accuracy(self):
        """Test accuracy with 50% overlap."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])  # Frames 0-24
        references = SegmentList([Segment(start=0.0, end=2.0)])  # Frames 0-49

        acc = frame_accuracy(predictions, references, fps=25.0, total_frames=50)

        # First 25 frames match (both in segment)
        # Last 25 frames: pred says no, ref says yes
        assert acc == 0.5


class TestTranslationMetrics:
    """Tests for translation metrics (basic tests without sacrebleu)."""

    def test_wer_perfect(self):
        """Test WER with perfect match."""
        from vltk.metrics.translation import wer

        predictions = ["hello world", "how are you"]
        references = ["hello world", "how are you"]

        error_rate = wer(predictions, references)

        assert error_rate == 0.0

    def test_wer_all_wrong(self):
        """Test WER with completely wrong predictions."""
        from vltk.metrics.translation import wer

        predictions = ["foo bar baz"]
        references = ["hello world"]

        error_rate = wer(predictions, references)

        # All words wrong
        assert error_rate > 0.0
