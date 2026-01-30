"""
Automatic segmentation tools for sign language videos.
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
