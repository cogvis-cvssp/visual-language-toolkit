"""Tests for metrics module."""

import numpy as np
import pytest

from sltk.data.core import Segment, SegmentList
from sltk.metrics.segmentation import (
    SegmentationResult,
    boundary_f1,
    boundary_f1_multi_tolerance,
    comprehensive_segmentation_metrics,
    confusion_matrix,
    frame_accuracy,
    label_accuracy,
    over_segmentation_rate,
    per_class_metrics,
    per_segment_iou,
    segment_iou,
    segmentation_metrics,
    segmentation_summary,
    under_segmentation_rate,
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
        from sltk.metrics.translation import wer

        predictions = ["hello world", "how are you"]
        references = ["hello world", "how are you"]

        error_rate = wer(predictions, references)

        assert error_rate == 0.0

    def test_wer_all_wrong(self):
        """Test WER with completely wrong predictions."""
        from sltk.metrics.translation import wer

        predictions = ["foo bar baz"]
        references = ["hello world"]

        error_rate = wer(predictions, references)

        # All words wrong
        assert error_rate > 0.0


# =============================================================================
# Comprehensive Segmentation Metrics Tests
# =============================================================================


class TestComprehensiveSegmentationMetrics:
    """Tests for comprehensive_segmentation_metrics function."""

    def test_perfect_match(self):
        """Test with perfect predictions."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        result = comprehensive_segmentation_metrics(segments, segments)

        assert isinstance(result, SegmentationResult)
        assert result.boundary_precision == 1.0
        assert result.boundary_recall == 1.0
        assert result.boundary_f1 == 1.0
        assert result.mean_iou == 1.0
        assert result.label_accuracy == 1.0
        assert result.num_matched == 2
        assert len(result.unmatched_predictions) == 0
        assert len(result.unmatched_references) == 0

    def test_no_overlap(self):
        """Test with no overlap between predictions and references."""
        predictions = SegmentList([Segment(start=0.0, end=1.0, label="A")])
        references = SegmentList([Segment(start=5.0, end=6.0, label="B")])

        result = comprehensive_segmentation_metrics(predictions, references)

        assert result.mean_iou == 0.0
        assert result.num_matched == 0
        assert len(result.unmatched_predictions) == 1
        assert len(result.unmatched_references) == 1

    def test_partial_label_match(self):
        """Test label accuracy with partial matches."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="WRONG"),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        result = comprehensive_segmentation_metrics(predictions, references, match_labels=False)

        # Both segments match by IoU, but only one has correct label
        assert result.num_matched == 2
        assert result.label_accuracy == 0.5

    def test_empty_segments(self):
        """Test with empty segment lists."""
        empty = SegmentList([])

        result = comprehensive_segmentation_metrics(empty, empty)

        # Perfect score for empty
        assert result.boundary_f1 == 1.0
        assert result.mean_iou == 1.0
        assert result.label_accuracy == 1.0

    def test_multi_tolerance_boundary_f1(self):
        """Test boundary F1 at multiple tolerances."""
        predictions = SegmentList([Segment(start=0.0, end=1.08)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        result = comprehensive_segmentation_metrics(predictions, references)

        # Boundary at 1.08 vs 1.0 - 80ms difference
        # Should match at 100ms and 200ms tolerance, not at 50ms
        assert result.boundary_f1_50ms < 1.0
        assert result.boundary_f1_100ms == 1.0
        assert result.boundary_f1_200ms == 1.0

    def test_to_dict(self):
        """Test conversion to dictionary."""
        segments = SegmentList([Segment(start=0.0, end=1.0, label="A")])

        result = comprehensive_segmentation_metrics(segments, segments)
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert "boundary_f1" in result_dict
        assert "mean_iou" in result_dict
        assert "per_class_f1" in result_dict

    def test_to_summary_dict(self):
        """Test conversion to summary dictionary."""
        segments = SegmentList([Segment(start=0.0, end=1.0, label="A")])

        result = comprehensive_segmentation_metrics(segments, segments)
        summary = result.to_summary_dict()

        assert isinstance(summary, dict)
        assert "boundary_f1" in summary
        assert "mean_iou" in summary
        # Summary should not have detailed metrics
        assert "per_class_f1" not in summary


class TestBoundaryF1MultiTolerance:
    """Tests for boundary_f1_multi_tolerance function."""

    def test_default_tolerances(self):
        """Test with default tolerance values."""
        segments = SegmentList([Segment(start=0.0, end=1.0)])

        scores = boundary_f1_multi_tolerance(segments, segments)

        assert "f1_50ms" in scores
        assert "f1_100ms" in scores
        assert "f1_200ms" in scores
        assert scores["f1_50ms"] == 1.0
        assert scores["f1_100ms"] == 1.0
        assert scores["f1_200ms"] == 1.0

    def test_custom_tolerances(self):
        """Test with custom tolerance values."""
        segments = SegmentList([Segment(start=0.0, end=1.0)])

        scores = boundary_f1_multi_tolerance(segments, segments, tolerances_sec=[0.01, 0.025, 0.5])

        assert "f1_10ms" in scores
        assert "f1_25ms" in scores
        assert "f1_500ms" in scores


class TestLabelAccuracy:
    """Tests for label_accuracy function."""

    def test_perfect_labels(self):
        """Test with all correct labels."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        acc = label_accuracy(segments, segments)

        assert acc == 1.0

    def test_wrong_labels(self):
        """Test with wrong labels."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="X"),
                Segment(start=2.0, end=3.0, label="Y"),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        acc = label_accuracy(predictions, references)

        assert acc == 0.0

    def test_empty_input(self):
        """Test with empty input."""
        empty = SegmentList([])
        non_empty = SegmentList([Segment(start=0.0, end=1.0, label="A")])

        assert label_accuracy(empty, non_empty) == 0.0
        assert label_accuracy(non_empty, empty) == 0.0


class TestOverSegmentationRate:
    """Tests for over_segmentation_rate function."""

    def test_no_over_segmentation(self):
        """Test with no over-segmentation."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        rate = over_segmentation_rate(predictions, references)

        assert rate == 0.0

    def test_over_segmentation(self):
        """Test with over-segmentation (multiple preds per ref)."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=0.5),
                Segment(start=0.5, end=1.0),
            ]
        )
        references = SegmentList([Segment(start=0.0, end=1.0)])

        rate = over_segmentation_rate(predictions, references, iou_threshold=0.1)

        # 2 predictions for 1 reference -> rate = 2 - 1 = 1.0
        assert rate == 1.0

    def test_empty_references(self):
        """Test with empty references."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([])

        rate = over_segmentation_rate(predictions, references)

        assert rate == 0.0


class TestUnderSegmentationRate:
    """Tests for under_segmentation_rate function."""

    def test_no_under_segmentation(self):
        """Test with no under-segmentation."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        rate = under_segmentation_rate(predictions, references)

        assert rate == 0.0

    def test_under_segmentation(self):
        """Test with under-segmentation (one pred covers multiple refs)."""
        predictions = SegmentList([Segment(start=0.0, end=2.0)])
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0),
                Segment(start=1.0, end=2.0),
            ]
        )

        rate = under_segmentation_rate(predictions, references, iou_threshold=0.1)

        # 1 prediction covers 2 references -> rate = 2 - 1 = 1.0
        assert rate == 1.0

    def test_empty_predictions(self):
        """Test with empty predictions."""
        predictions = SegmentList([])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        rate = under_segmentation_rate(predictions, references)

        assert rate == 0.0


class TestPerSegmentIoU:
    """Tests for per_segment_iou function."""

    def test_all_matched(self):
        """Test with all segments matched."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        details = per_segment_iou(segments, segments)

        assert len(details) == 2
        assert all(d["matched"] for d in details)
        assert all(d["iou"] == 1.0 for d in details)

    def test_unmatched_segments(self):
        """Test with unmatched segments."""
        predictions = SegmentList([Segment(start=0.0, end=1.0, label="A")])
        references = SegmentList([Segment(start=5.0, end=6.0, label="B")])

        details = per_segment_iou(predictions, references)

        # Should have 2 entries: 1 unmatched pred, 1 unmatched ref
        assert len(details) == 2
        unmatched = [d for d in details if not d["matched"]]
        assert len(unmatched) == 2

    def test_boundary_errors(self):
        """Test boundary error calculation."""
        predictions = SegmentList([Segment(start=0.1, end=1.1)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        details = per_segment_iou(predictions, references)

        assert len(details) == 1
        assert details[0]["matched"]
        assert abs(details[0]["boundary_error_start"] - 0.1) < 0.001
        assert abs(details[0]["boundary_error_end"] - 0.1) < 0.001


class TestPerClassMetrics:
    """Tests for per_class_metrics function."""

    def test_single_class(self):
        """Test with single class."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="A"),
            ]
        )

        metrics = per_class_metrics(segments, segments)

        assert "A" in metrics
        assert metrics["A"]["precision"] == 1.0
        assert metrics["A"]["recall"] == 1.0
        assert metrics["A"]["f1"] == 1.0
        assert metrics["A"]["count"] == 2

    def test_multiple_classes(self):
        """Test with multiple classes."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
                Segment(start=4.0, end=5.0, label="C"),
            ]
        )

        metrics = per_class_metrics(segments, segments)

        assert len(metrics) == 3
        assert all(m["f1"] == 1.0 for m in metrics.values())

    def test_class_confusion(self):
        """Test metrics when classes are confused."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="A"),  # Wrong, should be B
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        metrics = per_class_metrics(predictions, references)

        # Class A: 1 TP (correct pred), 1 FP (extra pred) -> precision = 0.5
        assert metrics["A"]["precision"] == 0.5
        # Class B: 0 TP, 1 FN (missed) -> recall = 0
        assert metrics["B"]["recall"] == 0.0


class TestConfusionMatrix:
    """Tests for confusion_matrix function."""

    def test_perfect_matrix(self):
        """Test confusion matrix with perfect predictions."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        cm = confusion_matrix(segments, segments)

        assert cm["A"]["A"] == 1
        assert cm["B"]["B"] == 1
        assert cm["A"]["B"] == 0
        assert cm["B"]["A"] == 0

    def test_confused_matrix(self):
        """Test confusion matrix with confused predictions."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="B"),  # Wrong
                Segment(start=2.0, end=3.0, label="A"),  # Wrong
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        cm = confusion_matrix(predictions, references)

        # Pred B matched with Ref A
        assert cm["B"]["A"] == 1
        # Pred A matched with Ref B
        assert cm["A"]["B"] == 1


class TestSegmentationSummary:
    """Tests for segmentation_summary function."""

    def test_summary_structure(self):
        """Test summary dictionary structure."""
        segments = SegmentList([Segment(start=0.0, end=1.0, label="A")])

        summary = segmentation_summary(segments, segments)

        assert "overview" in summary
        assert "boundary_metrics" in summary
        assert "iou_metrics" in summary
        assert "label_metrics" in summary
        assert "segmentation_quality" in summary
        assert "per_class" in summary

    def test_summary_with_fps(self):
        """Test summary with fps and duration."""
        segments = SegmentList([Segment(start=0.0, end=1.0, label="A")])

        summary = segmentation_summary(segments, segments, fps=25.0, total_duration=2.0)

        assert "frame_accuracy" in summary
        assert summary["frame_accuracy"] == 1.0

    def test_summary_overview_counts(self):
        """Test summary overview counts."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
            ]
        )

        summary = segmentation_summary(predictions, references)

        assert summary["overview"]["num_predictions"] == 2
        assert summary["overview"]["num_references"] == 1


class TestSegmentMatchingEdgeCases:
    """Tests for edge cases in segment matching."""

    def test_none_labels(self):
        """Test segments with None labels."""
        predictions = SegmentList([Segment(start=0.0, end=1.0, label=None)])
        references = SegmentList([Segment(start=0.0, end=1.0, label=None)])

        result = comprehensive_segmentation_metrics(predictions, references)

        assert result.num_matched == 1
        assert result.label_accuracy == 1.0

    def test_iou_threshold(self):
        """Test IoU threshold for matching."""
        predictions = SegmentList([Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=0.9, end=1.9)])

        # IoU = 0.1 / 1.9 ~= 0.053
        result_high = comprehensive_segmentation_metrics(predictions, references, iou_threshold=0.1)
        result_low = comprehensive_segmentation_metrics(predictions, references, iou_threshold=0.01)

        assert result_high.num_matched == 0
        assert result_low.num_matched == 1

    def test_greedy_matching(self):
        """Test greedy matching prefers highest IoU."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0),  # Perfect match
                Segment(start=0.5, end=1.5),  # Partial match
            ]
        )

        result = comprehensive_segmentation_metrics(predictions, references, iou_threshold=0.3)

        # Should match with the perfect overlap
        assert result.num_matched == 1
        assert len(result.matches) == 1
        assert result.matches[0].iou == 1.0


class TestBleuBrevityPenalty:
    """Tests that BLEU-4 applies brevity penalty correctly."""

    def test_bleu4_includes_brevity_penalty(self):
        """Short translations should have lower bleu4 than raw 4-gram precision."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu

        # Short predictions vs longer references triggers brevity penalty
        predictions = ["the cat"]
        references = ["the cat sat on the mat"]

        scores = _compute_bleu(predictions, references)

        # bleu4 (combined with BP) should be <= raw bleu1 precision
        # because brevity penalty reduces the score for short translations
        assert scores["bleu4"] <= scores["bleu1"]

    def test_bleu4_equals_sacrebleu_score(self):
        """bleu4 should match sacrebleu's .score (combined BLEU-4 with BP)."""
        sacrebleu = pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu

        predictions = ["the cat sat"]
        references = ["the cat sat on the mat by the door"]

        scores = _compute_bleu(predictions, references)
        direct = sacrebleu.corpus_bleu(
            [p.lower() for p in predictions],
            [[r.lower() for r in references]],
            smooth_method="exp",
            smooth_value=0.0,
        )

        assert scores["bleu4"] == direct.score

    def test_translation_metrics_wrapper_keys(self):
        """translation_metrics() should return all requested metric keys."""
        pytest.importorskip("sacrebleu")
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import translation_metrics

        preds = ["hello world", "how are you"]
        refs = ["hello there", "how are you doing"]

        result = translation_metrics(preds, refs)

        assert "bleu1" in result
        assert "bleu2" in result
        assert "bleu3" in result
        assert "bleu4" in result
        assert "rouge_l" in result


class TestConfusionMatrixFPFN:
    """Tests that confusion matrix labels FP and FN correctly."""

    def test_unmatched_prediction_is_fp(self):
        """Unmatched predictions should appear in <FP> column, not <FN>."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=5.0, end=6.0, label="B"),  # No matching reference
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
            ]
        )

        cm = confusion_matrix(predictions, references)

        # Unmatched pred "B" is a false positive
        assert cm["B"]["<FP>"] == 1
        # Should NOT be in <FN> column
        assert cm["B"]["<FN>"] == 0

    def test_unmatched_reference_is_fn(self):
        """Unmatched references should appear in <FN> row, not <FP>."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=5.0, end=6.0, label="C"),  # No matching prediction
            ]
        )

        cm = confusion_matrix(predictions, references)

        # Unmatched ref "C" is a false negative
        assert cm["<FN>"]["C"] == 1
        # Should NOT be in <FP> row
        assert cm["<FP>"]["C"] == 0

    def test_mixed_fp_fn(self):
        """Test with both unmatched predictions and references."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),  # Matches
                Segment(start=10.0, end=11.0, label="X"),  # FP
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),  # Matches
                Segment(start=20.0, end=21.0, label="Y"),  # FN
            ]
        )

        cm = confusion_matrix(predictions, references)

        assert cm["A"]["A"] == 1  # Correct match
        assert cm["X"]["<FP>"] == 1  # Unmatched pred = FP
        assert cm["<FN>"]["Y"] == 1  # Unmatched ref = FN


class TestLabelPrecisionRecallF1:
    """Tests for label precision, recall, and F1 in comprehensive metrics."""

    def test_perfect_labels(self):
        """All matched segments with correct labels → perfect P/R/F1."""
        segments = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        result = comprehensive_segmentation_metrics(segments, segments)

        assert result.label_precision == 1.0
        assert result.label_recall == 1.0
        assert result.label_f1 == 1.0

    def test_all_wrong_labels(self):
        """All matched segments with wrong labels → zero P/R/F1."""
        predictions = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="X"),
                Segment(start=2.0, end=3.0, label="Y"),
            ]
        )
        references = SegmentList(
            [
                Segment(start=0.0, end=1.0, label="A"),
                Segment(start=2.0, end=3.0, label="B"),
            ]
        )

        result = comprehensive_segmentation_metrics(predictions, references, match_labels=False)

        assert result.label_precision == 0.0
        assert result.label_recall == 0.0
        assert result.label_f1 == 0.0


class TestBleurtScore:
    """Tests for BLEURT learned metric."""

    def test_perfect_match_high_score(self):
        """Identical sentences should score close to 1."""
        pytest.importorskip("bleurt_pytorch")
        from sltk.metrics.translation import bleurt_score

        score = bleurt_score(
            ["the cat sat on the mat"],
            ["the cat sat on the mat"],
        )
        assert score > 0.9

    def test_bad_match_low_score(self):
        """Completely unrelated sentences should score low."""
        pytest.importorskip("bleurt_pytorch")
        from sltk.metrics.translation import bleurt_score

        score = bleurt_score(
            ["purple elephants dance on clouds"],
            ["the cat sat on the mat"],
        )
        assert score < 0.5

    def test_multiple_pairs(self):
        """Score should be the mean across all pairs."""
        pytest.importorskip("bleurt_pytorch")
        from sltk.metrics.translation import bleurt_score

        preds = ["the cat sat on the mat", "totally wrong unrelated text"]
        refs = ["the cat sat on the mat", "the dog ran in the park"]

        score = bleurt_score(preds, refs)
        # Mean of one good and one bad pair
        assert 0.2 < score < 0.9

    def test_via_translation_metrics(self):
        """BLEURT should be accessible through translation_metrics()."""
        pytest.importorskip("bleurt_pytorch")
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import translation_metrics

        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on the mat"]

        result = translation_metrics(preds, refs, metrics=["bleu4", "bleurt"])
        assert "bleurt" in result
        assert "bleu4" in result
        assert result["bleurt"] > 0.9


# =============================================================================
# chrF / TER Translation Metrics Tests
# =============================================================================


class TestChrFScore:
    """Tests for chrF/chrF++ score."""

    def test_identical_strings_high_score(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import chrf_score

        score = chrf_score(["the cat sat on the mat"], ["the cat sat on the mat"])
        assert score > 90.0

    def test_different_strings_lower_score(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import chrf_score

        score = chrf_score(["purple elephants fly"], ["the cat sat on the mat"])
        assert score < 50.0

    def test_word_order_zero_vs_two(self):
        """chrF (word_order=0) and chrF++ (word_order=2) should differ."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import chrf_score

        preds = ["the cat sat on the mat"]
        refs = ["a cat is sitting on a mat"]

        chrf = chrf_score(preds, refs, word_order=0)
        chrfpp = chrf_score(preds, refs, word_order=2)
        # They should produce different scores
        assert chrf != chrfpp

    def test_via_translation_metrics(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import translation_metrics

        preds = ["hello world"]
        refs = ["hello world"]
        result = translation_metrics(preds, refs, metrics=["chrf"])
        assert "chrf" in result
        assert result["chrf"] > 90.0


class TestTERScore:
    """Tests for Translation Edit Rate."""

    def test_identical_strings_zero(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import ter_score

        score = ter_score(["the cat sat on the mat"], ["the cat sat on the mat"])
        assert score == 0.0

    def test_edits_increase_score(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import ter_score

        score = ter_score(["the dog ran in the park"], ["the cat sat on the mat"])
        assert score > 0.0

    def test_via_translation_metrics(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import translation_metrics

        preds = ["hello world"]
        refs = ["hello world"]
        result = translation_metrics(preds, refs, metrics=["ter"])
        assert "ter" in result
        assert result["ter"] == 0.0


class TestMeteorScore:
    """Tests for METEOR score."""

    def test_identical_strings(self):
        try:
            from nltk.corpus import wordnet

            wordnet.synsets("test")
        except LookupError:
            pytest.skip("WordNet not downloaded")

        from sltk.metrics.translation import meteor_score

        score = meteor_score(["the cat sat on the mat"], ["the cat sat on the mat"])
        assert score > 0.95

    def test_different_strings(self):
        try:
            from nltk.corpus import wordnet

            wordnet.synsets("test")
        except LookupError:
            pytest.skip("WordNet not downloaded")

        from sltk.metrics.translation import meteor_score

        score = meteor_score(["purple elephants fly"], ["the cat sat on the mat"])
        assert score < 0.5

    def test_via_translation_metrics(self):
        try:
            from nltk.corpus import wordnet

            wordnet.synsets("test")
        except LookupError:
            pytest.skip("WordNet not downloaded")

        from sltk.metrics.translation import translation_metrics

        preds = ["hello world"]
        refs = ["hello world"]
        result = translation_metrics(preds, refs, metrics=["meteor"])
        assert "meteor" in result
        assert result["meteor"] > 0.9


@pytest.mark.slow
class TestBERTScoreMetric:
    """Tests for BERTScore metric."""

    def test_identical_strings_high(self):
        pytest.importorskip("bert_score")
        from sltk.metrics.translation import bert_score_metric

        score = bert_score_metric(
            ["the cat sat on the mat"],
            ["the cat sat on the mat"],
        )
        assert score > 0.9

    def test_different_strings_lower(self):
        pytest.importorskip("bert_score")
        from sltk.metrics.translation import bert_score_metric

        score = bert_score_metric(
            ["purple elephants dance on clouds"],
            ["the cat sat on the mat"],
        )
        assert score < 0.9


# =============================================================================
# Production Pose Metrics Tests
# =============================================================================


class TestMPJPE:
    """Tests for Mean Per Joint Position Error."""

    def test_identical_poses_zero(self):
        from sltk.metrics.production import mpjpe

        poses = np.random.randn(10, 17, 3)
        assert mpjpe(poses, poses) == 0.0

    def test_known_displacement(self):
        from sltk.metrics.production import mpjpe

        ref = np.zeros((5, 4, 3))
        pred = np.ones((5, 4, 3))
        # Each joint displaced by sqrt(3) in 3D
        expected = np.sqrt(3.0)
        assert abs(mpjpe(pred, ref) - expected) < 1e-6

    def test_nan_handling(self):
        from sltk.metrics.production import mpjpe

        ref = np.zeros((3, 4, 3))
        pred = np.ones((3, 4, 3))
        pred[0, 0, :] = np.nan  # One invalid joint
        # Should still compute, skipping NaN joints
        result = mpjpe(pred, ref)
        assert np.isfinite(result)
        assert result > 0.0

    def test_joint_weights(self):
        from sltk.metrics.production import mpjpe

        ref = np.zeros((5, 4, 3))
        pred = np.ones((5, 4, 3))
        unweighted = mpjpe(pred, ref)
        # All joints have identical error, so a true weighted MEAN is invariant
        # to the weights and stays in coordinate units (not scaled by them).
        assert mpjpe(pred, ref, joint_weights=np.array([2.0, 1.0, 1.0, 1.0])) == pytest.approx(
            unweighted
        )
        assert mpjpe(pred, ref, joint_weights=np.full(4, 3.0)) == pytest.approx(unweighted)

        # With unequal per-joint error, emphasizing the higher-error joint raises
        # the weighted mean and emphasizing the lower-error joint lowers it.
        ref2 = np.zeros((1, 2, 3))
        pred2 = np.zeros((1, 2, 3))
        pred2[0, 0] = 1.0  # joint 0 error = sqrt(3); joint 1 error = 0
        base = mpjpe(pred2, ref2)
        emph_high = mpjpe(pred2, ref2, joint_weights=np.array([3.0, 1.0]))
        emph_low = mpjpe(pred2, ref2, joint_weights=np.array([1.0, 3.0]))
        assert emph_high > base > emph_low

    def test_shape_mismatch_raises(self):
        from sltk.metrics.production import mpjpe

        with pytest.raises(ValueError):
            mpjpe(np.zeros((5, 4, 3)), np.zeros((5, 3, 3)))

    def test_single_frame(self):
        from sltk.metrics.production import mpjpe

        ref = np.zeros((4, 3))
        pred = np.ones((4, 3))
        result = mpjpe(pred, ref)
        assert result > 0.0


class TestPAMPJPE:
    """Tests for Procrustes-Aligned MPJPE."""

    def test_rotation_invariance(self):
        from sltk.metrics.production import mpjpe, pa_mpjpe

        ref = np.random.randn(10, 17, 3)
        # Rotate 90 degrees around z-axis
        R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
        pred = ref @ R.T
        # PA-MPJPE should be near zero after alignment
        assert pa_mpjpe(pred, ref) < 1e-6
        # Raw MPJPE should be larger
        assert mpjpe(pred, ref) > pa_mpjpe(pred, ref)

    def test_scale_invariance(self):
        from sltk.metrics.production import pa_mpjpe

        ref = np.random.randn(10, 17, 3)
        pred = ref * 2.0  # Scaled version
        # PA-MPJPE should be near zero after alignment
        assert pa_mpjpe(pred, ref) < 1e-6

    def test_pa_leq_unaligned(self):
        """PA-MPJPE should always be <= raw MPJPE."""
        from sltk.metrics.production import mpjpe, pa_mpjpe

        ref = np.random.randn(10, 17, 3)
        pred = ref + np.random.randn(10, 17, 3) * 0.5
        assert pa_mpjpe(pred, ref) <= mpjpe(pred, ref) + 1e-10


class TestPCK:
    """Tests for Percentage of Correct Keypoints."""

    def test_perfect_score(self):
        from sltk.metrics.production import pck

        poses = np.random.randn(10, 17, 3)
        assert pck(poses, poses) == 1.0

    def test_threshold_sensitivity(self):
        from sltk.metrics.production import pck

        ref = np.zeros((5, 4, 3))
        pred = np.zeros((5, 4, 3))
        pred[:, :, 0] = 0.1  # Displace x by 0.1

        assert pck(pred, ref, threshold=0.2) == 1.0  # All within
        assert pck(pred, ref, threshold=0.05) == 0.0  # None within

    def test_partial_correct(self):
        from sltk.metrics.production import pck

        ref = np.zeros((1, 4, 3))
        pred = np.zeros((1, 4, 3))
        pred[0, 0, 0] = 0.01  # Close
        pred[0, 1, 0] = 0.01  # Close
        pred[0, 2, 0] = 1.0  # Far
        pred[0, 3, 0] = 1.0  # Far

        result = pck(pred, ref, threshold=0.05)
        assert abs(result - 0.5) < 1e-6


class TestDTWMJE:
    """Tests for Dynamic Time Warping Mean Joint Error."""

    def test_same_length_identical(self):
        from sltk.metrics.production import dtw_mje

        poses = np.random.randn(10, 4, 3)
        assert dtw_mje(poses, poses) < 1e-10

    def test_different_lengths(self):
        from sltk.metrics.production import dtw_mje

        pred = np.random.randn(8, 4, 3)
        ref = np.random.randn(12, 4, 3)
        # Should not raise
        result = dtw_mje(pred, ref)
        assert np.isfinite(result)

    def test_temporal_shift_resilience(self):
        """DTW should handle temporal shifts better than raw frame-wise comparison."""
        from sltk.metrics.production import dtw_mje, mpjpe

        base = np.random.randn(20, 4, 3)
        # Shifted version (remove first 2, pad end)
        shifted = np.concatenate([base[2:], base[-2:]], axis=0)
        # DTW should find better alignment than raw
        dtw_err = dtw_mje(shifted, base)
        raw_err = mpjpe(shifted, base)
        assert dtw_err <= raw_err + 1e-10


class TestAPE:
    """Tests for Average Position Error."""

    def test_returns_correct_shape(self):
        from sltk.metrics.production import ape

        pred = np.random.randn(10, 4, 3)
        ref = np.random.randn(10, 4, 3)
        result = ape(pred, ref)
        assert result.shape == (10,)

    def test_identical_poses_zeros(self):
        from sltk.metrics.production import ape

        poses = np.random.randn(10, 4, 3)
        result = ape(poses, poses)
        assert np.allclose(result, 0.0)


class TestFGD:
    """Tests for Frechet Gesture Distance."""

    def test_same_distribution_near_zero(self):
        from sltk.metrics.production import fgd

        np.random.seed(42)
        seqs = [np.random.randn(20, 4, 3) for _ in range(50)]
        score = fgd(seqs, seqs)
        assert score < 1.0

    def test_different_distributions_higher(self):
        from sltk.metrics.production import fgd

        np.random.seed(42)
        seqs_a = [np.random.randn(20, 4, 3) for _ in range(50)]
        seqs_b = [np.random.randn(20, 4, 3) + 10.0 for _ in range(50)]
        score = fgd(seqs_a, seqs_b)
        assert score > 1.0


class TestProductionMetricsWrapper:
    """Tests for production_metrics wrapper."""

    def test_default_metrics(self):
        from sltk.metrics.production import production_metrics

        pred = np.random.randn(10, 4, 3)
        ref = np.random.randn(10, 4, 3)
        result = production_metrics(pred, ref)
        assert "mpjpe" in result
        assert "pa_mpjpe" in result
        assert "pck" in result

    def test_custom_selection(self):
        from sltk.metrics.production import production_metrics

        pred = np.random.randn(10, 4, 3)
        ref = np.random.randn(10, 4, 3)
        result = production_metrics(pred, ref, metrics=["mpjpe", "ape_mean"])
        assert "mpjpe" in result
        assert "ape_mean" in result
        assert "pck" not in result

    def test_pose_sequence_input(self):
        from dataclasses import dataclass

        from sltk.metrics.production import production_metrics

        @dataclass
        class FakePoseSequence:
            data: np.ndarray

        pred = FakePoseSequence(data=np.random.randn(10, 4, 3))
        ref = FakePoseSequence(data=np.random.randn(10, 4, 3))
        result = production_metrics(pred, ref, metrics=["mpjpe"])
        assert "mpjpe" in result


# =============================================================================
# Production Video Metrics Tests
# =============================================================================


class TestSSIM:
    """Tests for Structural Similarity Index."""

    def test_identical_images(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import ssim

        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        assert ssim(img, img) > 0.99

    def test_different_images(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import ssim

        img1 = np.zeros((64, 64, 3), dtype=np.uint8)
        img2 = np.full((64, 64, 3), 255, dtype=np.uint8)
        assert ssim(img1, img2) < 0.1


class TestPSNR:
    """Tests for Peak Signal-to-Noise Ratio."""

    def test_identical_images_high(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import psnr

        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        # PSNR of identical images is inf
        result = psnr(img, img)
        assert result > 100.0 or np.isinf(result)

    def test_noisy_images_lower(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import psnr

        np.random.seed(42)
        img = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
        noisy = np.clip(img.astype(int) + np.random.randint(-30, 30, img.shape), 0, 255).astype(
            np.uint8
        )
        result = psnr(img, noisy)
        assert 10.0 < result < 50.0
