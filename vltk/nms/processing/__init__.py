"""Signal processing: validity masking, segmentation, and adaptive thresholds."""

from .validity import compute_validity_mask, filter_by_side, segment_valid_regions
from .adaptive import compute_adaptive_thresholds
from .utils import mask_to_regions, merge_regions, merge_mouth_events, build_idx_to_frame
