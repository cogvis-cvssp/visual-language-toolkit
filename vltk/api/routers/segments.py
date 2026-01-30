"""
Segmentation endpoints for VLTK API.

Handles segment detection, evaluation, and ELAN file operations.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from vltk.api.dependencies import validate_path
from vltk.api.models import (
    SegmentationEvalRequest,
    SegmentationRequest,
    SegmentData,
)

router = APIRouter(prefix="/api/segments", tags=["segments"])
logger = logging.getLogger(__name__)


@router.post("/detect")
async def detect_segments(request: SegmentationRequest):
    """
    Run automatic segmentation on pre-extracted features.
    """
    from vltk.segmentation import segment_video

    try:
        segments = segment_video(
            angle_path=request.angle_features_path,
            hamer_path=request.hamer_features_path,
            model_path=request.model_path,
            fps=request.fps,
            min_segment_duration=request.min_segment_duration,
        )

        return {
            "segments": [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ],
            "count": len(segments),
        }
    except Exception as e:
        raise HTTPException(500, f"Segmentation failed: {e}")


@router.post("/evaluate")
async def evaluate_segments(request: SegmentationEvalRequest):
    """
    Evaluate segmentation predictions against ground truth.
    """
    from vltk.io.elan import read_eaf
    from vltk.metrics.segmentation import segmentation_metrics

    try:
        predictions = read_eaf(request.predictions_path)
        references = read_eaf(request.references_path)

        metrics = segmentation_metrics(
            predictions,
            references,
            tolerance_sec=request.tolerance_sec,
        )

        return metrics
    except Exception as e:
        raise HTTPException(500, f"Evaluation failed: {e}")


@router.get("/load")
async def load_segments(path: str):
    """Load segments from ELAN file."""
    eaf_path = validate_path(path, must_exist=True)

    from vltk.io.elan import get_eaf_metadata, read_eaf

    try:
        metadata = get_eaf_metadata(eaf_path)
        segments = read_eaf(eaf_path)

        return {
            "metadata": metadata,
            "tiers": segments.tiers,
            "segments": [
                SegmentData(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ],
            "count": len(segments),
        }
    except Exception as e:
        raise HTTPException(500, f"Failed to load segments: {e}")


@router.post("/export")
async def export_segments(
    segments: list[SegmentData],
    output_path: str,
    video_path: str | None = None,
):
    """Export segments to ELAN format."""
    from vltk.data.core import Segment, SegmentList

    try:
        segment_list = SegmentList(
            [
                Segment(
                    start=s.start,
                    end=s.end,
                    label=s.label,
                    confidence=s.confidence,
                    tier=s.tier,
                )
                for s in segments
            ]
        )

        segment_list.to_elan(output_path, video_path=video_path)

        return {"status": "success", "path": output_path}
    except Exception as e:
        raise HTTPException(500, f"Export failed: {e}")
