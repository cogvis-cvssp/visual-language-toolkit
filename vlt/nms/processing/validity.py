"""Validity masking and segmentation for frame-level detection."""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def compute_validity_mask(
    eyelid, scores, pose, *, min_score=0.50, yaw_limit=0.8, require_eyelid=True, verbose=False
):
    """Create per-frame validity mask combining eyelid presence, score, and yaw."""
    n = len(eyelid)
    valid = np.ones(n, dtype=bool)

    if require_eyelid:
        eyelid_present = eyelid > 0
        valid &= eyelid_present
        if verbose:
            logger.info(
                "  Eyelid present: %d/%d frames (%.0f%%)",
                eyelid_present.sum(),
                n,
                100 * eyelid_present.mean(),
            )

    if scores is not None:
        score_ok = scores >= min_score
        before = valid.sum()
        valid &= score_ok
        if verbose:
            dropped = before - valid.sum()
            logger.info("  Score >= %s: dropped %d frames", min_score, dropped)

    if pose is not None and yaw_limit > 0:
        yaw = np.abs(pose[:, 1])
        frontal = yaw < yaw_limit
        before = valid.sum()
        valid &= frontal
        if verbose:
            dropped = before - valid.sum()
            logger.info("  Yaw < %.1f rad: dropped %d frames", yaw_limit, dropped)

    if verbose:
        logger.info("  Valid frames: %d/%d (%.0f%%)", valid.sum(), n, 100 * valid.mean())

    return valid


def segment_valid_regions(valid, min_segment=2, bridge_gap=2):
    """Extract contiguous runs of valid frames, dropping short segments."""
    if bridge_gap > 0:
        bridged = valid.copy()
        i = 0
        n = len(bridged)
        while i < n:
            if not bridged[i]:
                gap_start = i
                while i < n and not bridged[i]:
                    i += 1
                gap_len = i - gap_start
                if gap_len <= bridge_gap and gap_start > 0 and i < n:
                    bridged[gap_start:i] = True
            else:
                i += 1
        working = bridged
    else:
        working = valid

    segments = []
    i = 0
    n = len(working)
    while i < n:
        if working[i]:
            start = i
            while i < n and working[i]:
                i += 1
            length = i - start
            if length >= min_segment:
                segments.append((start, i))
        else:
            i += 1
    return segments
