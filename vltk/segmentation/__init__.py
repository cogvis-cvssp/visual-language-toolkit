"""
Automatic segmentation tools for sign language videos.

This module provides transformer-based sign boundary detection for
continuous sign language videos. Key features:

- SignSegmenter: Main class for loading models and running inference
- segment_video: Convenience function for one-line segmentation
- postprocess_segments: Post-processing to merge adjacent segments

Enhanced features (v2.0):
- Per-segment confidence scores (softmax probabilities)
- Boundary uncertainty estimates
- Multi-threshold segmentation for sensitivity analysis
"""

from vltk.segmentation.segmenter import (
    SignSegmenter,
    postprocess_segments,
    segment_video,
)

__all__ = [
    "SignSegmenter",
    "segment_video",
    "postprocess_segments",
]
