"""
Segmentation metrics for evaluating temporal boundaries.
"""

from typing import List, Dict, Optional
import numpy as np

from vltk.data.core import Segment, SegmentList


def segmentation_metrics(
    predictions: SegmentList,
    references: SegmentList,
    tolerance_sec: float = 0.1,
) -> Dict[str, float]:
    """
    Compute segmentation quality metrics.

    Args:
        predictions: Predicted segments
        references: Ground truth segments
        tolerance_sec: Boundary tolerance in seconds for "correct" boundaries

    Returns:
        Dictionary with metrics:
        - boundary_precision: Fraction of predicted boundaries near a reference
        - boundary_recall: Fraction of reference boundaries near a prediction
        - boundary_f1: F1 score of boundary detection
        - mean_iou: Mean intersection-over-union of matched segments

    Example:
        >>> preds = SegmentList([Segment(0, 1), Segment(1.5, 2.5)])
        >>> refs = SegmentList([Segment(0, 1.1), Segment(1.4, 2.6)])
        >>> scores = segmentation_metrics(preds, refs, tolerance_sec=0.2)
        >>> print(f"Boundary F1: {scores['boundary_f1']:.2f}")
    """
    pred_boundaries = _get_boundaries(predictions)
    ref_boundaries = _get_boundaries(references)

    # Boundary metrics
    b_precision = _boundary_precision(pred_boundaries, ref_boundaries, tolerance_sec)
    b_recall = _boundary_precision(ref_boundaries, pred_boundaries, tolerance_sec)
    b_f1 = _f1(b_precision, b_recall)

    # Segment IoU
    mean_iou = segment_iou(predictions, references)

    return {
        "boundary_precision": b_precision,
        "boundary_recall": b_recall,
        "boundary_f1": b_f1,
        "mean_iou": mean_iou,
    }


def boundary_f1(
    predictions: SegmentList,
    references: SegmentList,
    tolerance_sec: float = 0.1,
) -> float:
    """
    Compute boundary detection F1 score.

    Args:
        predictions: Predicted segments
        references: Ground truth segments
        tolerance_sec: Time tolerance for matching boundaries

    Returns:
        F1 score (0-1)
    """
    pred_boundaries = _get_boundaries(predictions)
    ref_boundaries = _get_boundaries(references)

    precision = _boundary_precision(pred_boundaries, ref_boundaries, tolerance_sec)
    recall = _boundary_precision(ref_boundaries, pred_boundaries, tolerance_sec)

    return _f1(precision, recall)


def segment_iou(
    predictions: SegmentList,
    references: SegmentList,
    match_labels: bool = False,
) -> float:
    """
    Compute mean IoU between matched segments.

    Uses greedy matching to pair predicted and reference segments,
    then computes mean IoU over matched pairs.

    Args:
        predictions: Predicted segments
        references: Ground truth segments
        match_labels: If True, only match segments with same label

    Returns:
        Mean IoU score (0-1)
    """
    if len(predictions) == 0 or len(references) == 0:
        return 0.0

    # Greedy matching by IoU
    ious = []
    used_refs = set()

    for pred in predictions:
        best_iou = 0.0
        best_ref_idx = None

        for i, ref in enumerate(references):
            if i in used_refs:
                continue

            # Optionally check label match
            if match_labels and pred.label != ref.label:
                continue

            iou = pred.iou(ref)
            if iou > best_iou:
                best_iou = iou
                best_ref_idx = i

        if best_ref_idx is not None and best_iou > 0:
            ious.append(best_iou)
            used_refs.add(best_ref_idx)

    return float(np.mean(ious)) if ious else 0.0


def frame_accuracy(
    predictions: SegmentList,
    references: SegmentList,
    fps: float,
    total_frames: int,
) -> float:
    """
    Compute frame-level accuracy.

    Each frame is classified as "in segment" or "not in segment",
    and accuracy is the fraction of frames with matching classification.

    Args:
        predictions: Predicted segments
        references: Ground truth segments
        fps: Frames per second
        total_frames: Total number of frames

    Returns:
        Accuracy (0-1)
    """
    pred_mask = _segments_to_frame_mask(predictions, fps, total_frames)
    ref_mask = _segments_to_frame_mask(references, fps, total_frames)

    return float(np.mean(pred_mask == ref_mask))


def _get_boundaries(segments: SegmentList) -> np.ndarray:
    """Extract all boundary times from segments."""
    boundaries = set()
    for seg in segments:
        boundaries.add(seg.start)
        boundaries.add(seg.end)
    return np.array(sorted(boundaries))


def _boundary_precision(
    predicted: np.ndarray,
    reference: np.ndarray,
    tolerance: float,
) -> float:
    """Fraction of predicted boundaries within tolerance of a reference."""
    if len(predicted) == 0:
        return 0.0
    if len(reference) == 0:
        return 0.0

    correct = 0
    for p in predicted:
        if np.any(np.abs(reference - p) <= tolerance):
            correct += 1

    return correct / len(predicted)


def _f1(precision: float, recall: float) -> float:
    """Compute F1 score from precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _segments_to_frame_mask(
    segments: SegmentList,
    fps: float,
    total_frames: int,
) -> np.ndarray:
    """Convert segments to binary frame mask."""
    mask = np.zeros(total_frames, dtype=bool)
    for seg in segments:
        start_frame = int(seg.start * fps)
        end_frame = int(seg.end * fps)
        mask[start_frame : min(end_frame, total_frames)] = True
    return mask
