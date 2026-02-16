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
from vltk.segmentation.segmenter_v2 import SignSegmenterV2

__all__ = [
    "SignSegmenter",
    "SignSegmenterV2",
    "segment_video",
    "postprocess_segments",
]
