"""
Evaluation metrics for sign language tasks.
"""

from sltk.metrics.production import (
    ape,
    dtw_mje,
    fgd,
    fid,
    mpjpe,
    pa_mpjpe,
    pck,
    production_metrics,
    psnr,
    psnr_video,
    ssim,
    ssim_video,
)
from sltk.metrics.registry import get_metric, list_metrics
from sltk.metrics.retrieval import class_ranks, class_retrieval_metrics
from sltk.metrics.segmentation import (
    SegmentationResult,
    SegmentMatch,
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
from sltk.metrics.translation import (
    bert_score_metric,
    bleu_score,
    bleurt_score,
    chrf_score,
    meteor_score,
    rouge_score,
    ter_score,
    translation_metrics,
    wer,
)

__all__ = [
    # Retrieval metrics
    "class_retrieval_metrics",
    "class_ranks",
    # Translation metrics
    "translation_metrics",
    "bleu_score",
    "rouge_score",
    "bleurt_score",
    "chrf_score",
    "ter_score",
    "meteor_score",
    "bert_score_metric",
    "wer",
    # Production metrics - pose
    "production_metrics",
    "mpjpe",
    "pa_mpjpe",
    "pck",
    "dtw_mje",
    "ape",
    "fgd",
    # Production metrics - video
    "ssim",
    "ssim_video",
    "psnr",
    "psnr_video",
    "fid",
    # Basic segmentation metrics
    "segmentation_metrics",
    "boundary_f1",
    "segment_iou",
    "frame_accuracy",
    # Comprehensive segmentation metrics
    "comprehensive_segmentation_metrics",
    "SegmentationResult",
    "SegmentMatch",
    "boundary_f1_multi_tolerance",
    "label_accuracy",
    "over_segmentation_rate",
    "under_segmentation_rate",
    "per_segment_iou",
    "per_class_metrics",
    "confusion_matrix",
    "segmentation_summary",
    # Registry introspection helpers
    "list_metrics",
    "get_metric",
]
