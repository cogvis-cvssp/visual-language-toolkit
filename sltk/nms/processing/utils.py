"""Utility functions for signal processing."""

import numpy as np


def as_valid_mask(valid, n):
    """Coerce the per-frame ``valid`` argument to a boolean mask of length ``n``.

    Returns an all-True mask when ``valid`` is None or not shaped like the signal,
    so callers that omit a real mask keep the prior (treat-all-as-valid) behavior.
    """
    if valid is None:
        return np.ones(n, dtype=bool)
    mask = np.asarray(valid, dtype=bool)
    if mask.shape[0] != n:
        return np.ones(n, dtype=bool)
    return mask


def build_idx_to_frame(successful_frames):
    """Build mapping from data index to video frame number."""
    return {i: int(successful_frames[i]) for i in range(len(successful_frames))}


def mask_to_regions(mask):
    """Convert a boolean mask to a list of (start, end) tuples. End is exclusive."""
    regions = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            start = i
            while i < n and mask[i]:
                i += 1
            regions.append((start, i))
        else:
            i += 1
    return regions


def merge_regions(regions, gap):
    """Merge regions separated by less than gap frames."""
    if not regions:
        return regions
    merged = [regions[0]]
    for start, end in regions[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged
