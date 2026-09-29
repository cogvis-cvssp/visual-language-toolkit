"""Adapter: read one IPN segment straight out of SLTK's per-video H5 files.

Converts a frame range of a video's NLF body H5 and WiLoR hand H5 into the
raw ``(body, right, left)`` numpy arrays :func:`sltk.indexing.preprocess_segment`
/ :class:`~sltk.indexing.detector.IndexDetector` expect.

Frame range convention: ``[start, end]`` is **inclusive** on both ends, matching
:func:`sltk.segmentation.postprocess.extract_segments` and the
``start_frame``/``end_frame`` fields of the segments JSON written by
``sltk segment`` -- so segments produced by SLTK's own segmenter can be fed to
:func:`load_segment` / :meth:`IndexDetector.predict_segments` without
adjustment.

This module only needs numpy + h5py (via :mod:`sltk.io.detections`), no torch,
so it can be imported and tested without a torch install.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# WiLoR handedness slot convention used throughout SLTK (see
# sltk.segmentation.h5_loader._fill_hand_features): 0 = left, 1 = right.
_LEFT, _RIGHT = 0, 1


def load_segment(
    nlf_h5: str | Path,
    wilor_h5: str | Path,
    start: int,
    end: int,
    person_id: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one segment's body + hand keypoints from SLTK per-video H5 files.

    Args:
        nlf_h5: NLF body H5 path (dense schema, ``keypoints_3d`` in the SMPL-X
            55-joint layout, ``keypoint_format == "smplx_55"``).
        wilor_h5: WiLoR hand H5 path (dense schema, ``keypoints_3d`` in the
            21-point WiLoR/MANO layout, per-detection ``handedness``).
        start: First frame of the segment, inclusive.
        end: Last frame of the segment, inclusive.
        person_id: Restrict to detections tagged with this person id (both
            files). ``None`` (default) uses the NLF file's
            ``primary_person_id`` attribute if present, else the person id of
            the first valid body detection in range, else no person
            filtering (single-signer files have no ``person_id`` data).

    Returns:
        ``(body, right, left)`` float32 arrays of shape ``(T, 55, 3)``,
        ``(T, 21, 3)``, ``(T, 21, 3)`` where ``T = end - start + 1``. Frames
        with no detection for a stream are filled by nearest-valid-frame hold
        (forward-fill, then backward-fill for any still-missing leading frames).

    Raises:
        ValueError: If ``end < start``, or if a stream has zero valid
            detections anywhere in ``[start, end]``.
    """
    from sltk.io.detections import load_detections

    if end < start:
        raise ValueError(f"end ({end}) must be >= start ({start})")

    nlf = load_detections(Path(nlf_h5))
    wilor = load_detections(Path(wilor_h5))

    last_frame = min(nlf.num_frames, wilor.num_frames) - 1
    if last_frame < 0:
        raise ValueError("nlf_h5 / wilor_h5 contain no frames")
    clamped_start = max(0, start)
    clamped_end = min(end, last_frame)
    if clamped_end < clamped_start:
        raise ValueError(
            f"segment [{start}, {end}] does not overlap the available frames " f"[0, {last_frame}]"
        )

    pid = _resolve_person_id(nlf, person_id)

    body, body_valid = _select_body(nlf, clamped_start, clamped_end, pid)
    right, right_valid = _select_hand(wilor, clamped_start, clamped_end, pid, _RIGHT)
    left, left_valid = _select_hand(wilor, clamped_start, clamped_end, pid, _LEFT)

    body = _hold_fill(body, body_valid, "body")
    right = _hold_fill(right, right_valid, "right hand")
    left = _hold_fill(left, left_valid, "left hand")

    return body, right, left


def frames_from_seconds(start_sec: float, end_sec: float, fps: float) -> tuple[int, int]:
    """Convert a ``[start_sec, end_sec)`` time range to an inclusive frame range.

    Matches :class:`sltk.data.core.Segment`'s convention, where ``end`` in
    seconds is an *exclusive* frame boundary (see how ``sltk pipeline`` builds
    ``Segment``/ELAN end times as ``(last_frame + 1) / fps``): the returned
    ``end_frame`` is ``round(end_sec * fps) - 1``, clamped to ``start_frame``.

    Args:
        start_sec: Segment start time, in seconds.
        end_sec: Segment end time, in seconds (exclusive frame boundary).
        fps: Video frame rate.

    Returns:
        ``(start_frame, end_frame)``, both inclusive.
    """
    start_frame = round(start_sec * fps)
    end_frame = max(start_frame, round(end_sec * fps) - 1)
    return start_frame, end_frame


def resolve_segment_frames(segments, nlf_h5: str | Path | None = None) -> list[tuple[int, int]]:
    """Normalise a mix of frame tuples and time-based segment objects to
    inclusive ``(start_frame, end_frame)`` tuples.

    Each item of ``segments`` is either an ``(start_frame, end_frame)`` tuple
    (used as-is), or an object with ``.start``/``.end`` attributes in seconds
    (e.g. :class:`sltk.data.core.Segment` or
    :class:`sltk.io.elan_roundtrip.SegmentInfo`), converted via
    :func:`frames_from_seconds` using ``nlf_h5``'s ``fps`` attribute.

    Args:
        segments: Iterable of frame tuples and/or time-based segment objects.
        nlf_h5: NLF H5 path to read ``fps`` from. Only required if any item is
            time-based.

    Returns:
        List of inclusive ``(start_frame, end_frame)`` tuples, in input order.

    Raises:
        TypeError: If an item is neither a 2-tuple nor has ``.start``/``.end``.
        ValueError: If a time-based item is given but ``nlf_h5`` is ``None``.
    """
    resolved: list[tuple[int, int]] = []
    fps: float | None = None
    for seg in segments:
        if isinstance(seg, (tuple, list)):
            start, end = seg
            resolved.append((int(start), int(end)))
            continue
        start_sec = getattr(seg, "start", None)
        end_sec = getattr(seg, "end", None)
        if start_sec is None or end_sec is None:
            raise TypeError(
                "Each segment must be an (start_frame, end_frame) tuple or an object "
                f"with .start/.end (seconds); got {seg!r}"
            )
        if fps is None:
            if nlf_h5 is None:
                raise ValueError("nlf_h5 is required to convert time-based segments to frames")
            from sltk.io.detections import load_detections

            fps = load_detections(Path(nlf_h5)).fps
        resolved.append(frames_from_seconds(start_sec, end_sec, fps))
    return resolved


def _resolve_person_id(nlf, person_id: int | None) -> int | None:
    """Pick the person id to filter detections by, or ``None`` for no filtering."""
    if person_id is not None:
        return int(person_id)

    primary = nlf.attrs.get("primary_person_id")
    if primary is not None:
        return int(primary)

    if nlf.person_id is not None:
        valid_idx = np.argwhere(nlf.valid)
        if len(valid_idx):
            t0, d0 = valid_idx[0]
            return int(nlf.person_id[t0, d0])

    return None


def _select_body(det, start: int, end: int, person_id: int | None):
    """First valid body detection per frame, optionally filtered by person id."""
    num_frames = end - start + 1
    num_joints = det.keypoints_3d.shape[2]
    out = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
    valid = np.zeros(num_frames, dtype=bool)

    for i, t in enumerate(range(start, end + 1)):
        for d in range(det.num_detections):
            if not det.valid[t, d]:
                continue
            if (
                person_id is not None
                and det.person_id is not None
                and int(det.person_id[t, d]) != person_id
            ):
                continue
            out[i] = det.keypoints_3d[t, d]
            valid[i] = True
            break

    return out, valid


def _select_hand(det, start: int, end: int, person_id: int | None, handedness: int):
    """First valid detection of the given hand side per frame."""
    num_frames = end - start + 1
    out = np.zeros((num_frames, 21, 3), dtype=np.float32)
    valid = np.zeros(num_frames, dtype=bool)

    if det.keypoints_3d is None or det.handedness is None:
        return out, valid

    for i, t in enumerate(range(start, end + 1)):
        for d in range(det.num_detections):
            if not det.valid[t, d]:
                continue
            if int(det.handedness[t, d]) != handedness:
                continue
            if (
                person_id is not None
                and det.person_id is not None
                and int(det.person_id[t, d]) != person_id
            ):
                continue
            out[i] = det.keypoints_3d[t, d]
            valid[i] = True
            break

    return out, valid


def _hold_fill(arr: np.ndarray, valid: np.ndarray, name: str) -> np.ndarray:
    """Nearest-valid-frame hold: forward-fill, then backward-fill leading gaps."""
    if not valid.any():
        raise ValueError(f"No valid {name} detections in the requested frame range.")

    n = len(valid)
    forward = np.full(n, -1, dtype=np.int64)
    last = -1
    for i in range(n):
        if valid[i]:
            last = i
        forward[i] = last

    backward = np.full(n, -1, dtype=np.int64)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if valid[i]:
            nxt = i
        backward[i] = nxt

    fill_idx = np.where(forward >= 0, forward, backward)
    return arr[fill_idx]
