"""
Automatic segmentation tools for sign language videos.
"""

from vltk.segmentation.segmenter import (
    SignSegmenter,
    segment_video,
    postprocess_segments,
)

__all__ = [
    "SignSegmenter",
    "segment_video",
    "postprocess_segments",
]
