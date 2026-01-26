"""
Visual Language Toolkit (VLTK)

A Python toolkit for sign language research: unified data loading,
feature extraction, evaluation metrics, and ELAN integration.
"""

__version__ = "0.1.0"

from vltk.data.core import PoseSequence, Segment, SegmentList, Sample

__all__ = [
    "PoseSequence",
    "Segment",
    "SegmentList",
    "Sample",
]
