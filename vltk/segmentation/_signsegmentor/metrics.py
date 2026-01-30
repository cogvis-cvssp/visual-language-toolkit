"""
Metrics for sign segmentation.

Simplified version for inference - only includes functions needed by the model.
Training-specific metrics with external dependencies are stubbed.
"""

import torch
import numpy as np

from vltk.segmentation._signsegmentor.constants import BEGIN_ID

# Try to import optional dependencies
try:
    from torchmetrics import F1Score
    HAS_TORCHMETRICS = True
except ImportError:
    HAS_TORCHMETRICS = False


def compute_segment_IoU(trgs, preds) -> float:
    """Compute IoU for segmentation predictions."""
    iou_scores = []
    for trg, pred in zip(trgs, preds):
        # Create copies to avoid modifying the original arrays
        trg_copy = np.copy(trg)
        pred_copy = np.copy(pred)

        # Replace all Begin with 1
        trg_copy[trg_copy == BEGIN_ID] = 1
        pred_copy[pred_copy == BEGIN_ID] = 1

        trg_copy = np.array(trg_copy)
        pred_copy = np.array(pred_copy)

        intersection = np.logical_and(pred_copy, trg_copy)
        union = np.logical_or(pred_copy, trg_copy)

        if np.sum(union) == 0:
            iou = 1 if np.sum(intersection) == 0 else 0
        else:
            iou = float(np.sum(intersection) / np.sum(union))

        iou_scores.append(iou)
    return float(np.mean(iou_scores))


def compute_f1_score(trg, pred):
    """Compute F1 score for multiclass classification."""
    if HAS_TORCHMETRICS:
        f1 = F1Score(task="multiclass", num_classes=3)
        p = torch.stack(pred)
        t = torch.stack(trg)
        return f1(p, t)
    else:
        # Fallback: simple accuracy
        p = torch.stack(pred)
        t = torch.stack(trg)
        return (p == t).float().mean()


def compute_segment_accuracy(trg, pred, begin_id=BEGIN_ID):
    """Compute segment boundary accuracy."""
    trg = torch.stack(trg)
    pred = torch.stack(pred)
    pred = (pred == begin_id).sum().item()
    total = (trg == begin_id).sum().item()
    if total == 0:
        return 0
    else:
        return pred / total


def compute_accuracy(trg, pred):
    """Compute overall accuracy."""
    trg = torch.stack(trg)
    pred = torch.stack(pred)
    score = (trg == pred).sum() / (trg.shape[0] * trg.shape[1])
    return score


def location_error(trg, pred):
    """Compute error-weighted position for error analysis."""
    sequence_length = len(trg[0])

    trg = torch.stack(trg)
    pred = torch.stack(pred)

    errors_by_position = (trg != pred)
    errors_by_position = torch.sum(errors_by_position, dim=0)

    # Calculate weighted sum
    weighted_sum = sum((pos + 1) * errors for pos, errors in enumerate(errors_by_position))

    # Calculate total errors
    total_errors = sum(errors_by_position)

    # Calculate error-weighted position
    error_weighted_pos = (weighted_sum / total_errors) - 1 if total_errors > 0 else 0

    # Normalize to range [-1, 1]
    normalized_error_weighted_pos = error_weighted_pos / sequence_length

    return normalized_error_weighted_pos
