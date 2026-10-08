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

    def test_empty_vs_empty_is_perfect(self):
        """Empty predictions and empty references is a perfect segmentation."""
        empty = SegmentList([])

        metrics = segmentation_metrics(empty, empty)

        assert metrics["boundary_precision"] == 1.0
        assert metrics["boundary_recall"] == 1.0
        assert metrics["boundary_f1"] == 1.0
        assert metrics["mean_iou"] == 1.0

    def test_mean_iou_matches_comprehensive(self):
        """segmentation_metrics()['mean_iou'] must equal comprehensive .mean_iou.

        Both route through the same greedy matcher (_match_segments). This is a
        regression guard against the two diverging greedy strategies that
        previously gave different mean_iou for the same input.
        """
        # Order-sensitive case that previously diverged: a worse prediction
        # listed first greedily stole the only reference.
        predictions = SegmentList([Segment(start=0.0, end=2.0), Segment(start=0.0, end=1.0)])
        references = SegmentList([Segment(start=0.0, end=1.0)])

        a = segmentation_metrics(predictions, references)["mean_iou"]
        b = comprehensive_segmentation_metrics(
            predictions, references, iou_threshold=0.0, match_labels=False
        ).mean_iou

        # Standard greedy-by-best-IoU pairs the perfect [0,1]/[0,1] match.
        assert a == b == 1.0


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

    def test_empty_vs_empty_is_perfect(self):
        """Empty predictions and empty references is a perfect segmentation."""
        empty = SegmentList([])

        assert boundary_f1(empty, empty) == 1.0

    def test_frame_derived_tolerance_boundary_matches(self):
        """A nominal 0.1s gap derived from frame/fps must match a 0.1s tolerance.

        33/30 == 1.1 evaluates to 1.1000000000000001, so the gap to a 30/30 == 1.0
        reference boundary is 0.10000000000000009 -- strictly greater than 0.1 in
        IEEE-754. The epsilon in boundary matching makes this exact-tolerance
        boundary match (F1 flips from 0.5 to 1.0).
        """
        fps = 30.0
        predictions = SegmentList([Segment(start=0.0, end=33 / fps)])  # ~1.1 (dirty float)
        references = SegmentList([Segment(start=0.0, end=30 / fps)])  # 1.0

        assert boundary_f1(predictions, references, tolerance_sec=0.1) == 1.0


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

        # One side empty -> no matches -> 0.0
        assert segment_iou(empty, non_empty) == 0.0
        assert segment_iou(non_empty, empty) == 0.0
        # Empty-pred AND empty-ref is a trivially-correct (perfect) segmentation.
        # This matches comprehensive_segmentation_metrics(empty, empty).mean_iou
        # and segmentation_metrics(empty, empty)["mean_iou"], which both return 1.0.
        assert segment_iou(empty, empty) == 1.0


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


def _skip_if_bleurt_unusable() -> None:
    """Skip the calling test if bleurt_pytorch is absent or has broken transitive imports."""
    try:
        import bleurt_pytorch  # noqa: F401
        import bleurt_pytorch.score  # noqa: F401 — triggers the transformers transitive import
    except (ImportError, Exception) as exc:
        pytest.skip(f"bleurt_pytorch not usable: {exc}")


@pytest.mark.integration  # downloads the BLEURT model
class TestBleurtScore:
    """Tests for BLEURT learned metric."""

    def test_perfect_match_high_score(self):
        """Identical sentences should score close to 1."""
        _skip_if_bleurt_unusable()
        from sltk.metrics.translation import bleurt_score

        score = bleurt_score(
            ["the cat sat on the mat"],
            ["the cat sat on the mat"],
        )
        assert score > 0.9

    def test_bad_match_low_score(self):
        """Completely unrelated sentences should score low."""
        _skip_if_bleurt_unusable()
        from sltk.metrics.translation import bleurt_score

        score = bleurt_score(
            ["purple elephants dance on clouds"],
            ["the cat sat on the mat"],
        )
        assert score < 0.5

    def test_multiple_pairs(self):
        """Score should be the mean across all pairs."""
        _skip_if_bleurt_unusable()
        from sltk.metrics.translation import bleurt_score

        preds = ["the cat sat on the mat", "totally wrong unrelated text"]
        refs = ["the cat sat on the mat", "the dog ran in the park"]

        score = bleurt_score(preds, refs)
        # Mean of one good and one bad pair
        assert 0.2 < score < 0.9

    def test_via_translation_metrics(self):
        """BLEURT should be accessible through translation_metrics()."""
        _skip_if_bleurt_unusable()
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
@pytest.mark.integration  # downloads a BERT model
class TestBERTScoreMetric:
    """Tests for BERTScore metric."""

    def test_identical_strings_high(self):
        pytest.importorskip("bert_score")
        from sltk.metrics.translation import bert_score_metric

        try:
            score = bert_score_metric(
                ["the cat sat on the mat"],
                ["the cat sat on the mat"],
            )
        except OverflowError as exc:
            pytest.skip(f"bert_score OverflowError with current PyTorch version: {exc}")
        assert score > 0.9

    def test_different_strings_lower(self):
        pytest.importorskip("bert_score")
        from sltk.metrics.translation import bert_score_metric

        try:
            score = bert_score_metric(
                ["purple elephants dance on clouds"],
                ["the cat sat on the mat"],
            )
        except OverflowError as exc:
            pytest.skip(f"bert_score OverflowError with current PyTorch version: {exc}")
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

    def test_skewed_length_matches_full_dtw(self):
        """Banded DTW must equal full (unbanded) DTW even for skewed lengths.

        Regression for the Sakoe-Chiba band bug: a band of max(T1,T2)//4+1
        excluded the optimal monotonic path when |T1-T2| exceeded the band
        (length ratios beyond ~1.4x), over-estimating the distance. The fixed
        band = max(max(T1,T2)//4+1, |T1-T2|) makes the destination corner always
        reachable, so the banded result equals the full-DTW optimum exactly.
        Reference-verified: previously 50-vs-120 was ~36% too high.
        """
        from sltk.metrics.production import dtw_mje

        def _full_dtw_mje(pred, ref):
            pred = np.asarray(pred, float)
            ref = np.asarray(ref, float)
            t1, t2 = pred.shape[0], ref.shape[0]
            cost = np.empty((t1, t2))
            for i in range(t1):
                for j in range(t2):
                    d = pred[i] - ref[j]
                    v = ~np.isnan(d).any(axis=-1)
                    dist = np.linalg.norm(np.where(np.isnan(d), 0.0, d), axis=-1)
                    cost[i, j] = dist[v].mean() if v.any() else 0.0
            dacc = np.full((t1, t2), np.inf)
            dacc[0, 0] = cost[0, 0]
            for i in range(t1):
                for j in range(t2):
                    if i == 0 and j == 0:
                        continue
                    cand = []
                    if i > 0:
                        cand.append(dacc[i - 1, j])
                    if j > 0:
                        cand.append(dacc[i, j - 1])
                    if i > 0 and j > 0:
                        cand.append(dacc[i - 1, j - 1])
                    dacc[i, j] = cost[i, j] + min(cand)
            i, j, n = t1 - 1, t2 - 1, 1
            while i > 0 or j > 0:
                if i == 0:
                    j -= 1
                elif j == 0:
                    i -= 1
                else:
                    cc = [
                        (dacc[i - 1, j - 1], i - 1, j - 1),
                        (dacc[i - 1, j], i - 1, j),
                        (dacc[i, j - 1], i, j - 1),
                    ]
                    _, i, j = min(cc, key=lambda x: x[0])
                n += 1
            return dacc[t1 - 1, t2 - 1] / n

        for t1, t2, seed in [(50, 120, 1), (20, 100, 4), (40, 55, 5), (8, 12, 9)]:
            rng = np.random.RandomState(seed)
            pred = rng.randn(t1, 4, 3)
            ref = rng.randn(t2, 4, 3)
            banded = dtw_mje(pred, ref)
            full = _full_dtw_mje(pred, ref)
            # Banded == full DTW optimum (0% error).
            assert banded == pytest.approx(full, rel=1e-12, abs=1e-12)

    def test_all_nan_frame_excluded_not_rewarded(self):
        """A fully-NaN frame-pair is excluded (nanmean policy), not scored 0.

        Old behavior gave an all-NaN frame cost 0.0, diluting the mean toward
        zero (under-counting error). Now it is NaN and dropped, mirroring mpjpe.
        """
        from sltk.metrics.production import dtw_mje

        rng = np.random.RandomState(11)
        pred = rng.randn(4, 4, 3)
        ref = pred + 0.5  # constant per-frame offset -> error sqrt(3)*0.5
        expected = np.sqrt(3) * 0.5
        # NaN out frame 1 in both: that frame-pair has no valid joints.
        pred_n = pred.copy()
        ref_n = ref.copy()
        pred_n[1] = np.nan
        ref_n[1] = np.nan
        # Excluded -> stays at the honest constant offset, not diluted toward 0.
        assert dtw_mje(pred_n, ref_n) == pytest.approx(expected)

    def test_fully_nan_returns_nan(self):
        from sltk.metrics.production import dtw_mje

        allnan = np.full((4, 4, 3), np.nan)
        assert np.isnan(dtw_mje(allnan, allnan))

    def test_empty_input_returns_nan(self):
        from sltk.metrics.production import dtw_mje

        empty = np.empty((0, 4, 3))
        assert np.isnan(dtw_mje(empty, np.random.randn(5, 4, 3)))

    def test_non_finite_cost_raises(self):
        from sltk.metrics.production import _dtw_path

        cost = np.full((3, 3), np.inf)
        cost[0, 0] = 0.0
        with pytest.raises(ValueError, match="destination"):
            _dtw_path(cost)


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

    def test_identical_inputs_exactly_zero(self):
        from sltk.metrics.production import fgd

        np.random.seed(5)
        seqs = [np.random.randn(20, 4, 3) for _ in range(30)]
        assert fgd(seqs, seqs) == pytest.approx(0.0, abs=1e-6)

    def test_single_sample_raises(self):
        from sltk.metrics.production import fgd

        with pytest.raises(ValueError, match="at least 2"):
            fgd([np.random.randn(20, 4, 3)], [np.random.randn(20, 4, 3)])

    def test_empty_raises(self):
        from sltk.metrics.production import fgd

        with pytest.raises(ValueError, match="at least 2"):
            fgd([], [])

    def test_matches_analytic_gaussian_frechet(self):
        """The Frechet core ||dmu||^2 + Tr(C1+C2-2 sqrt(C1 C2)) matches the
        analytic distance between two known Gaussians (within sampling error).

        Verifies the FGD math directly on a controlled feature distribution
        rather than the pose->feature embedding (which is metric-by-construction
        but not analytically tractable).
        """
        from scipy import linalg

        rng = np.random.RandomState(9)
        d, n = 6, 4000
        mu1 = np.zeros(d)
        mu2 = np.ones(d) * 2.0
        a = rng.randn(d, d)
        c1 = a @ a.T / d
        b = rng.randn(d, d)
        c2 = b @ b.T / d
        s1 = rng.multivariate_normal(mu1, c1, n)
        s2 = rng.multivariate_normal(mu2, c2, n)

        covmean = np.real(linalg.sqrtm(c1 @ c2))
        analytic = (mu2 - mu1) @ (mu2 - mu1) + np.trace(c1 + c2 - 2 * covmean)

        m1, cc1 = s1.mean(0), np.cov(s1, rowvar=False)
        m2, cc2 = s2.mean(0), np.cov(s2, rowvar=False)
        diff = m1 - m2
        eps = np.eye(d) * 1e-6
        cm = np.real(linalg.sqrtm((cc1 + eps) @ (cc2 + eps)))
        empirical = diff @ diff + np.trace(cc1 + cc2 - 2 * cm)
        # Within 2% of the analytic value (Monte-Carlo sampling error).
        assert empirical == pytest.approx(analytic, rel=0.02)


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

    def test_uint8_matches_skimage_255(self):
        """uint8 English case is unchanged vs skimage with data_range=255."""
        sk = pytest.importorskip("skimage.metrics")
        from sltk.metrics.production import ssim

        rng = np.random.RandomState(3)
        a = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        b = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        ref = float(sk.structural_similarity(a, b, channel_axis=2, data_range=255))
        assert ssim(a, b) == pytest.approx(ref)

    def test_argument_order_independent(self):
        """data_range from BOTH images -> ssim(a,b) == ssim(b,a) for float input."""
        pytest.importorskip("skimage")
        from sltk.metrics.production import ssim

        rng = np.random.RandomState(8)
        a = rng.rand(64, 64, 3) * 0.3
        b = a + rng.randn(64, 64, 3) * 0.01
        assert ssim(a, b) == pytest.approx(ssim(b, a))

    def test_too_small_image_raises(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import ssim

        with pytest.raises(ValueError, match="window"):
            ssim(np.zeros((3, 3, 3), np.uint8), np.zeros((3, 3, 3), np.uint8))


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

    def test_uint8_matches_skimage_255(self):
        """uint8 English case unchanged vs skimage with data_range=255."""
        sk = pytest.importorskip("skimage.metrics")
        from sltk.metrics.production import psnr

        rng = np.random.RandomState(3)
        a = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        b = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        ref = float(sk.peak_signal_noise_ratio(a, b, data_range=255))
        assert psnr(a, b) == pytest.approx(ref)

    def test_narrow_range_float_is_sensible(self):
        """Narrow-range float predictions get a sane positive PSNR.

        Before the fix the data_range was read from image1 only; a narrow [0,
        0.3] float scored against a peak of 255 produced negative / nonsensical
        dB. Now the range is inferred from both images and matches skimage with
        the combined max-min.
        """
        sk = pytest.importorskip("skimage.metrics")
        from sltk.metrics.production import psnr

        rng = np.random.RandomState(8)
        a = rng.rand(64, 64, 3) * 0.3
        b = a + rng.randn(64, 64, 3) * 0.01
        dr = float(max(a.max(), b.max()) - min(a.min(), b.min()))
        ref = sk.peak_signal_noise_ratio(a, b, data_range=dr)
        assert psnr(a, b) == pytest.approx(ref)
        assert psnr(a, b) > 0.0

    def test_argument_order_independent(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import psnr

        rng = np.random.RandomState(8)
        a = rng.rand(64, 64, 3) * 0.3
        b = a + rng.randn(64, 64, 3) * 0.01
        assert psnr(a, b) == pytest.approx(psnr(b, a))


class TestVideoQualityEdges:
    """Edge / empty-input behavior for the video metric variants."""

    def test_psnr_video_empty_returns_nan(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import psnr_video

        empty = np.empty((0, 64, 64, 3), dtype=np.uint8)
        assert np.isnan(psnr_video(empty, empty))

    def test_ssim_video_empty_returns_nan(self):
        pytest.importorskip("skimage")
        from sltk.metrics.production import ssim_video

        empty = np.empty((0, 64, 64, 3), dtype=np.uint8)
        assert np.isnan(ssim_video(empty, empty))

    def test_ssim_video_consistent_data_range(self):
        """ssim_video uses a single data_range across frames (uint8 -> 255)."""
        sk = pytest.importorskip("skimage.metrics")
        from sltk.metrics.production import ssim_video

        rng = np.random.RandomState(1)
        v1 = rng.randint(0, 255, (3, 64, 64, 3), dtype=np.uint8)
        v2 = rng.randint(0, 255, (3, 64, 64, 3), dtype=np.uint8)
        expected = float(
            np.mean(
                [
                    sk.structural_similarity(v1[t], v2[t], channel_axis=2, data_range=255)
                    for t in range(3)
                ]
            )
        )
        assert ssim_video(v1, v2) == pytest.approx(expected)


# =============================================================================
# Multilingual Translation Metrics Tests
# =============================================================================


class TestMultilingualBLEU:
    """BLEU multilingual support and English backward-compat."""

    def test_english_default_unchanged(self):
        """lang='en' (default) must reproduce the historical 13a tokenizer."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu

        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on a mat"]
        # Reference values produced by the 13a tokenizer (historical default).
        explicit_13a = _compute_bleu(preds, refs, tokenize="13a")
        default = _compute_bleu(preds, refs)
        assert default == explicit_13a

    def test_chinese_identical_scores_100(self):
        """Identical Chinese sentence: 13a tokenizer gives 0, 'zh' gives ~100."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu

        zh = ["猫坐在垫子上"]  # "the cat sits on the mat"
        broken = _compute_bleu(zh, zh, lang="en")
        fixed = _compute_bleu(zh, zh, lang="zh")
        assert broken["bleu4"] == 0.0
        assert fixed["bleu4"] == 100.0  # exact: clamp removes float-eps overshoot

    def test_score_clamped_to_100(self):
        """A perfect Chinese match must never exceed 100.0 (clamp)."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import bleu_score

        zh = ["猫坐在垫子上"]
        assert bleu_score(zh, zh, lang="zh") <= 100.0
        assert bleu_score(zh, zh, lang="zh") == 100.0

    def test_explicit_tokenize_overrides_lang(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu

        zh = ["猫坐在垫子上"]
        # tokenize='13a' forced even though lang='zh' -> back to broken 0.0
        assert _compute_bleu(zh, zh, lang="zh", tokenize="13a")["bleu4"] == 0.0

    def test_empty_input_returns_zeros(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import _compute_bleu, bleu_score

        assert _compute_bleu([], []) == {f"bleu{n}": 0.0 for n in range(1, 5)}
        assert bleu_score([], []) == 0.0


class TestMultilingualROUGE:
    """ROUGE-L multilingual support and English backward-compat."""

    def test_english_default_unchanged(self):
        """lang='en' keeps use_stemmer=True and whitespace tokenization."""
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import rouge_score

        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on a mat"]
        explicit = rouge_score(preds, refs, use_stemmer=True)
        default = rouge_score(preds, refs)
        assert default == explicit

    def test_chinese_identical_scores_one(self):
        """Char tokenizer makes an identical Chinese sentence score ~1.0."""
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import rouge_score

        zh = ["猫坐在垫子上"]
        assert rouge_score(zh, zh, lang="zh") == pytest.approx(1.0)

    def test_chinese_different_gives_partial_credit(self):
        """Different Chinese sentences get char-level partial credit, not 0/1."""
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import rouge_score

        pred = ["猫坐在垫子上"]
        ref = ["狗坐在垫子上"]  # 1 char differs
        score = rouge_score(pred, ref, lang="zh")
        assert 0.0 < score < 1.0


class TestMultilingualTER:
    """TER multilingual support and English backward-compat."""

    def test_english_default_unchanged(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import ter_score

        preds = ["the cat sat on the mat"]
        refs = ["the cat sat on a mat"]
        explicit = ter_score(preds, refs, normalized=False, asian_support=False)
        assert ter_score(preds, refs) == explicit

    def test_chinese_near_identical_low_score(self):
        """Near-identical Chinese TER drops from 100 (broken) to a true low."""
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import ter_score

        pred = ["猫坐在垫子上面"]  # one extra char
        ref = ["猫坐在垫子上"]
        broken = ter_score(pred, ref, lang="en")
        fixed = ter_score(pred, ref, lang="zh")
        assert broken == 100.0
        assert fixed < 100.0
        assert fixed == pytest.approx(100.0 / 6.0)  # 1 edit over 6 ref chars

    def test_empty_input_zero(self):
        pytest.importorskip("sacrebleu")
        from sltk.metrics.translation import ter_score

        assert ter_score([], []) == 0.0


class TestMultilingualWER:
    """WER multilingual / char-level support and English backward-compat."""

    def test_english_default_unchanged(self):
        from sltk.metrics.translation import wer

        preds = ["hello world", "how are you today"]
        refs = ["hello there", "how are you doing today"]
        # Default (word-level) must equal the historical behavior.
        assert wer(preds, refs) == wer(preds, refs, lang="en", char_level=False)

    def test_english_matches_jiwer(self):
        jiwer = pytest.importorskip("jiwer")
        from sltk.metrics.translation import wer

        preds = ["hello world", "how are you today", "the cat sat on the mat"]
        refs = ["hello there", "how are you doing today", "the cat sat on a mat"]
        ours = wer(preds, refs)
        ref = jiwer.wer([r.lower() for r in refs], [p.lower() for p in preds])
        assert ours == pytest.approx(ref)

    def test_chinese_char_level_identical_zero(self):
        from sltk.metrics.translation import wer

        zh = ["猫坐在垫子上"]
        assert wer(zh, zh, lang="zh") == 0.0

    def test_chinese_char_level_matches_jiwer(self):
        jiwer = pytest.importorskip("jiwer")
        from sltk.metrics.translation import wer

        pred = ["猫坐在垫子上"]
        ref = ["狗坐在垫子上"]  # 1 of 6 chars differs
        ours = wer(pred, ref, lang="zh")
        ref_jiwer = jiwer.wer(
            [" ".join(list(ref[0]))],
            [" ".join(list(pred[0]))],
        )
        assert ours == pytest.approx(ref_jiwer)
        assert ours == pytest.approx(1.0 / 6.0)


class TestTranslationMetricsRobustness:
    """translation_metrics name validation, empty input, lang threading."""

    def test_unknown_metric_raises(self):
        from sltk.metrics.translation import translation_metrics

        with pytest.raises(ValueError, match="Unknown translation metric"):
            translation_metrics(["a"], ["b"], metrics=["bleu4", "not_a_metric"])

    def test_empty_input_returns_zero_dict(self):
        from sltk.metrics.translation import translation_metrics

        result = translation_metrics([], [], metrics=["bleu1", "bleu4", "rouge_l"])
        assert result == {"bleu1": 0.0, "bleu4": 0.0, "rouge_l": 0.0}

    def test_lang_threaded_to_chinese(self):
        """lang='zh' should fix bleu4/rouge_l/chrf/ter for identical Chinese."""
        pytest.importorskip("sacrebleu")
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import translation_metrics

        zh = ["猫坐在垫子上"]
        result = translation_metrics(zh, zh, metrics=["bleu4", "rouge_l", "chrf", "ter"], lang="zh")
        assert result["bleu4"] == 100.0
        assert result["rouge_l"] == pytest.approx(1.0)
        assert result["chrf"] == pytest.approx(100.0)
        assert result["ter"] == 0.0

    def test_english_default_dict_unchanged(self):
        """A fixed English corpus must yield the exact same default dict."""
        pytest.importorskip("sacrebleu")
        pytest.importorskip("rouge_score")
        from sltk.metrics.translation import translation_metrics

        preds = ["hello world", "how are you today", "the cat sat on the mat"]
        refs = ["hello there", "how are you doing today", "the cat sat on a mat"]
        result = translation_metrics(preds, refs)
        # approx (not exact ==): BLEU is computed in float64 and the last ~2 ULPs
        # vary across platforms / sacrebleu builds (CI saw ...070975 vs ...070969).
        assert result == pytest.approx(
            {
                "bleu1": 76.67036788577695,
                "bleu2": 62.60109323720783,
                "bleu3": 56.49121006070969,
                "bleu4": 45.12558641030306,
                "rouge_l": 0.7407407407407408,
            }
        )


class TestMetricInfoRegistry:
    """Tests for the METRIC_INFO scale-metadata map."""

    def test_scale_and_direction(self):
        from sltk.metrics.registry import get_metric_info

        assert get_metric_info("bleu4") == {"scale": "0-100", "higher_is_better": True}
        assert get_metric_info("chrf")["scale"] == "0-100"
        assert get_metric_info("ter") == {"scale": "0-100", "higher_is_better": False}
        assert get_metric_info("rouge_l") == {"scale": "0-1", "higher_is_better": True}
        assert get_metric_info("meteor")["scale"] == "0-1"
        assert get_metric_info("wer") == {"scale": "0-inf", "higher_is_better": False}

    def test_production_and_segmentation_present(self):
        from sltk.metrics.registry import METRIC_INFO

        for name in ("mpjpe", "pa_mpjpe", "pck", "boundary_f1", "mean_iou"):
            assert name in METRIC_INFO
        # MPJPE: unbounded error, lower better.
        assert METRIC_INFO["mpjpe"] == {"scale": "0-inf", "higher_is_better": False}
        # PCK: fraction, higher better.
        assert METRIC_INFO["pck"] == {"scale": "0-1", "higher_is_better": True}

    def test_unknown_metric_raises(self):
        from sltk.metrics.registry import get_metric_info

        with pytest.raises(KeyError):
            get_metric_info("does_not_exist")
