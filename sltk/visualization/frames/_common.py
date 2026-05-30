"""Shared helpers for the frame-level visualization subsystems.

Holds the logger, hdf5plugin registration, the frame-accurate video reader,
the ``--viz`` spec parser, and the module-level Umeyama similarity solver used
by both the stitched-avatar and aligned-composite render paths.
"""

from __future__ import annotations

import logging
import os  # noqa: F401  (re-exported for the package's public surface)
from pathlib import Path  # noqa: F401  (re-exported for the package's public surface)

import numpy as np

# Register hdf5plugin filters (LZ4 etc.) so we can read H5 files written by
# the extractors. Without this, h5py raises a confusing
# "Can't open directory /usr/local/hdf5/lib/plugin" on dataset reads.
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

logger = logging.getLogger("sltk.visualization.frames")


def _read_exact_frame(cap, frame_num: int):
    """Seek to *frame_num* and return ``(ret, frame)`` for that exact index.

    OpenCV's ``cap.set(CAP_PROP_POS_FRAMES, n)`` is unreliable on
    inter-frame-compressed codecs (H.264/H.265 etc.): the decoder may land on
    the nearest keyframe and ``read()`` then returns a *different* frame than
    requested. Because pose detections are looked up by the exact ``frame_num``
    into the H5, that silently desyncs the overlay from the pose.

    To stay frame-accurate we seek, then check the decoder's reported position
    via ``CAP_PROP_POS_FRAMES`` after the read. If it overshot we cannot
    recover that frame, but if it landed *before* the target (typical: snapped
    back to a keyframe) we decode forward until we reach ``frame_num``.

    Args:
        cap: An open ``cv2.VideoCapture``.
        frame_num: Zero-based frame index to return.

    Returns:
        ``(ret, frame)`` exactly as ``cap.read()`` would, but for the requested
        index. ``ret`` is ``False`` if the frame could not be reached.
    """
    import cv2

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    if not ret:
        return ret, frame
    # POS_FRAMES reports the index of the *next* frame to be read, so after a
    # successful read of index i it equals i + 1.
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
    while ret and pos < frame_num:
        ret, frame = cap.read()
        pos += 1
    if pos != frame_num:
        # Seek overshot the target (only possible with a broken/under-seekable
        # source); the requested frame is unreachable from here.
        return False, frame
    return ret, frame


def parse_viz_spec(spec: str) -> tuple[str, int, int]:
    """Parse a ``--viz`` CLI argument into a mode and frame range.

    Args:
        spec: One of ``"video"``, a single frame number (``"50"``),
            or a colon-separated range (``"10:20"``).

    Returns:
        ``(mode, start, end)`` where *mode* is ``"video"``, ``"frame"``,
        or ``"range"``.  For ``"video"`` mode, *start* and *end* are both 0.
    """
    if spec.strip().lower() == "video":
        return ("video", 0, 0)
    if ":" in spec:
        parts = spec.split(":")
        return ("range", int(parts[0]), int(parts[1]))
    return ("frame", int(spec), int(spec) + 1)


def _umeyama_align(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form similarity transform (Umeyama 1991) — module-level helper.

    Finds ``s, R, t`` minimising ``|| s * R @ src_i + t  -  dst_i ||²``.
    Returns a proper rotation (handles reflections).
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    src_mu = src.mean(axis=0)
    dst_mu = dst.mean(axis=0)
    src_c = src - src_mu
    dst_c = dst - dst_mu
    sigma2 = (src_c**2).sum() / n
    H = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float((D * np.diag(S)).sum() / max(sigma2, 1e-12))
    t = dst_mu - s * (R @ src_mu)
    return s, R, t
