"""Region-of-interest cropping utilities for sign language video.

This package provides GPU-accelerated, batched cropping functions that can be
used both by the extraction pipeline and standalone by data-loading pipelines.

Generic ROI cropping::

    from sltk.cropping import crop_roi_batched, landmarks_to_bboxes
    crops = crop_roi_batched(images, bboxes, output_size=96)

Lip-specific cropping::

    from sltk.cropping import crop_lips_from_landmarks, crop_lips_from_video
    crops = crop_lips_from_landmarks(images, face_landmarks)
"""

from sltk.cropping.lips import (
    ALL_LIP_INDICES,
    INNER_LIP_INDICES,
    OUTER_LIP_INDICES,
    LipCropConfig,
    crop_lips_from_landmarks,
    crop_lips_from_video,
    extract_lip_landmarks,
)
from sltk.cropping.roi import crop_roi_batched, landmarks_to_bboxes

__all__ = [
    # Generic ROI
    "crop_roi_batched",
    "landmarks_to_bboxes",
    # Lip-specific
    "LipCropConfig",
    "ALL_LIP_INDICES",
    "OUTER_LIP_INDICES",
    "INNER_LIP_INDICES",
    "crop_lips_from_landmarks",
    "crop_lips_from_video",
    "extract_lip_landmarks",
]
