"""H5 feature extraction pipeline for WiLoR hand pose data.

Converts WiLoR HDF5 files to 192-dimensional feature tensors:
  - Left hand: global_orient (6D) + hand_pose (15 joints x 6D) = 96 dims
  - Right hand: same = 96 dims
  - Total: 192 dims

The 6D rotation representation drops the last column of each 3x3 rotation
matrix (Zhou et al. 2019).

Adapted from segmenterv2/segmenter/data/h5_loader.py.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

try:
    import hdf5plugin  # noqa: F401 - registers LZ4/other compression filters
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Slot must be active in at least this fraction of frames to count as a real person.
_PERSON_PRESENCE_THRESHOLD = 0.05


# SMPLX-55 joint indices for each hand (kept for h5_loader internal use).
_SMPLX_LEFT_HAND_IDXS: list[int] = [20] + list(range(22, 37))
_SMPLX_RIGHT_HAND_IDXS: list[int] = [21] + list(range(37, 52))


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrices to 6D representation (Zhou et al. 2019).

    Args:
        matrix: ``(..., 3, 3)`` array.

    Returns:
        ``(..., 6)`` array — first two columns of the rotation matrix, flattened.
    """
    batch_dim = matrix.shape[:-2]
    return matrix[..., :2, :].copy().reshape(*batch_dim, 6)


# ---------------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------------


def _box_center(box_xyxy: np.ndarray) -> tuple[float, float]:
    return (float(box_xyxy[0]) + float(box_xyxy[2])) / 2, (
        float(box_xyxy[1]) + float(box_xyxy[3])
    ) / 2


def _center_in_box(cx: float, cy: float, box: np.ndarray, padding: float = 0.0) -> bool:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = x2 - x1, y2 - y1
    return (
        x1 - padding * bw <= cx <= x2 + padding * bw
        and y1 - padding * bh <= cy <= y2 + padding * bh
    )


def _find_person_for_hand(
    hand_box: np.ndarray,
    hand_side: int,
    kp2d_frame: np.ndarray,
    active_in_frame: list[int],
    kpt_bbox_padding: float = 0.35,
) -> int | None:
    """Find which person owns this WiLoR hand detection using NLF 2D keypoints.

    Builds a padded bounding box from the person's projected wrist + finger
    keypoints (same side as *hand_side*) and checks whether the WiLoR hand
    centre falls inside it.  Side-aware: a WiLoR left hand is tested against
    the NLF left-hand keypoints of each person, never the right — this prevents
    cross-assignment when two persons' hands are close together.

    Args:
        hand_box: WiLoR hand bounding box ``(4,)`` xyxy.
        hand_side: 0 = left, 1 = right.
        kp2d_frame: NLF 2D keypoints for this frame, ``(D_body, 55, 2)``.
        active_in_frame: Person slots that are persistent **and** detected in
            this frame.
        kpt_bbox_padding: Fractional padding added around the keypoint envelope
            before the containment test.  0.35 gives ~35% extra space on each
            side to absorb NLF projection error and extended arm poses.

    Returns:
        Person slot index, or ``None`` if the hand centre lies outside every
        person's hand region (hand is discarded by the caller).
    """
    cx, cy = _box_center(hand_box)
    idxs = _SMPLX_LEFT_HAND_IDXS if hand_side == 0 else _SMPLX_RIGHT_HAND_IDXS
    for p in active_in_frame:
        kpts = kp2d_frame[p, idxs]  # (16, 2)  — wrist + 15 finger joints
        x1, y1 = float(kpts[:, 0].min()), float(kpts[:, 1].min())
        x2, y2 = float(kpts[:, 0].max()), float(kpts[:, 1].max())
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)  # guard against degenerate kpts
        if (
            x1 - kpt_bbox_padding * bw <= cx <= x2 + kpt_bbox_padding * bw
            and y1 - kpt_bbox_padding * bh <= cy <= y2 + kpt_bbox_padding * bh
        ):
            return p
    return None


def _find_containing_person(
    hand_box: np.ndarray,
    body_boxes: np.ndarray,
    active_in_frame: list[int],
    padding: float = 0.15,
) -> int | None:
    """Fallback: find person whose body bbox contains the hand centre.

    Used when NLF 2D keypoints are unavailable.  Returns ``None`` if the hand
    centre falls outside every active body box.
    """
    cx, cy = _box_center(hand_box)
    for p in active_in_frame:
        if _center_in_box(cx, cy, body_boxes[p], padding):
            return p
    return None


# ---------------------------------------------------------------------------
# Multi-person feature extraction
# ---------------------------------------------------------------------------


def h5_to_features_multi_person(
    wilor_path: Path,
    nlf_path: Path,
    select_primary: bool = True,
) -> dict[str, torch.Tensor]:
    """Build per-person 192-dim feature tensors, assigning WiLoR hands via NLF keypoints.

    Strategy
    --------
    Person identity is established by :func:`~sltk.tracking.track_persons`:
    slots active in ≥5 % of frames are kept, then sorted left-to-right so
    person_id 0 is always the leftmost signer.

    For each WiLoR hand, side-aware 2D keypoint containment (or body bbox
    fallback) assigns it to the correct person.

    When ``select_primary=True`` and multiple persons are present, only the
    person closest to the frame centre is returned — as a bare ``{"": tensor}``
    single-person result.  This is the default because most sign-language
    recordings have one signer of interest.  Pass ``select_primary=False`` to
    get separate ``{"__person_0": …, "__person_1": …}`` tensors.

    Args:
        wilor_path: WiLoR hand-pose H5 file.
        nlf_path: NLF body H5 file for the same video.
        select_primary: Return only the most-central signer when multiple
            persons are detected.  Default ``True``.

    Returns:
        ``{"": tensor}`` for single-person (or primary-selected) videos.
        ``{"__person_0": t0, "__person_1": t1, ...}`` for multi-person videos
        when ``select_primary=False``, person_ids are left-to-right.
    """
    from sltk.io.detections import load_detections
    from sltk.tracking.person_tracker import _find_person_for_hand, track_persons

    wilor_det = load_detections(wilor_path)
    nlf_det = load_detections(nlf_path)

    T = wilor_det.num_frames
    T_nlf = nlf_det.num_frames
    T_eff = min(T, T_nlf)

    if T != T_nlf:
        logger.warning(
            "%s vs %s: frame count mismatch (%d vs %d); processing %d frames.",
            wilor_path.name,
            nlf_path.name,
            T,
            T_nlf,
            T_eff,
        )

    # ---- Consistent left-to-right person tracking ---------------------------
    tracking = track_persons(nlf_det, select_primary=select_primary)

    avg_persons = float(nlf_det.valid[:T_eff].sum(axis=1).mean())
    logger.info(
        "%s: avg %.2f persons/frame, %d persistent person(s), primary=%s",
        wilor_path.name,
        avg_persons,
        tracking.num_persons,
        tracking.primary_person_id,
    )

    if tracking.num_persons <= 1:
        return {"": h5_to_features(wilor_path)}

    # ---- Resolve effective primary person -----------------------------------
    # When select_primary=True we always want a single output regardless of
    # whether frame dimensions are available for centre-distance ranking.
    # Fall back to person_id=0 (leftmost) when no centre can be computed.
    if select_primary:
        effective_pid = (
            tracking.primary_person_id
            if tracking.primary_person_id is not None
            else tracking.tracks[0].person_id  # leftmost as default
        )
    else:
        effective_pid = None  # build all persons

    persons_to_build: list[int] = (
        [effective_pid] if effective_pid is not None else [t.person_id for t in tracking.tracks]
    )

    # ---- MANO params --------------------------------------------------------
    if wilor_det.boxes is None:
        logger.warning(
            "%s: WiLoR H5 has no bounding boxes — cannot spatially assign hands.",
            wilor_path.name,
        )
        feat = h5_to_features(wilor_path)
        if effective_pid is not None:
            return {"": feat}
        return {f"__person_{t.person_id}": feat for t in tracking.tracks}

    go_all = wilor_det.params.get("mano/global_orient")  # (T, D_w, 1, 3, 3)
    hp_all = wilor_det.params.get("mano/hand_pose")  # (T, D_w, 15, 3, 3)

    if go_all is None or hp_all is None or wilor_det.handedness is None:
        logger.warning(
            "%s: WiLoR H5 has no MANO params; returning zero features.",
            wilor_path.name,
        )
        zero = torch.zeros((T, 192), dtype=torch.float32)
        if effective_pid is not None:
            return {"": zero}
        return {f"__person_{t.person_id}": zero for t in tracking.tracks}

    kp2d = nlf_det.keypoints_2d  # (T, D_body, 55, 2) or None
    if kp2d is None:
        logger.warning(
            "%s: NLF file has no 2D keypoints; falling back to body bbox "
            "containment for hand assignment.",
            nlf_path.name,
        )

    # Map person_id → slot_idx for quick lookup.
    pid_to_slot = {t.person_id: t.slot_idx for t in tracking.tracks}

    feat_arrays: dict[int, np.ndarray] = {
        pid: np.zeros((T, 2, 96), dtype=np.float32) for pid in persons_to_build
    }

    # ---- Per-frame assignment -----------------------------------------------
    for t in range(T_eff):
        valid_p = nlf_det.valid[t]

        if effective_pid is not None:
            # Single-person path: only assign hands to the selected person's slot.
            p_slot = pid_to_slot[effective_pid]
            if not valid_p[p_slot]:
                continue
            active_in_frame = [p_slot]
        else:
            active_in_frame = [
                pid_to_slot[pid] for pid in persons_to_build if valid_p[pid_to_slot[pid]]
            ]

        if not active_in_frame:
            continue

        filled: dict[int, set[int]] = {s: set() for s in active_in_frame}

        for d in range(wilor_det.num_detections):
            if not wilor_det.valid[t, d]:
                continue
            hand_slot = int(wilor_det.handedness[t, d])
            if hand_slot not in (0, 1):
                continue

            person_slot = _find_person_for_hand(
                wilor_det.boxes[t, d],
                hand_slot,
                kp2d[t] if kp2d is not None else None,
                nlf_det.boxes[t] if nlf_det.boxes is not None else None,
                active_in_frame,
            )

            if person_slot is None or hand_slot in filled[person_slot]:
                continue

            filled[person_slot].add(hand_slot)
            pid = int(tracking.slot_to_id[person_slot])
            if pid not in feat_arrays:
                continue

            go_6d = matrix_to_rotation_6d(go_all[t, d].squeeze(0))
            hp_6d = matrix_to_rotation_6d(hp_all[t, d].reshape(15, 3, 3)).reshape(15, 6)
            feat_arrays[pid][t, hand_slot] = np.concatenate([hp_6d.reshape(-1), go_6d])

    # ---- Return -------------------------------------------------------------
    if effective_pid is not None:
        return {"": torch.tensor(feat_arrays[effective_pid], dtype=torch.float32).reshape(T, -1)}

    return {
        f"__person_{pid}": torch.tensor(arr, dtype=torch.float32).reshape(T, -1)
        for pid, arr in sorted(feat_arrays.items())
    }


# ---------------------------------------------------------------------------
# Single-person feature extraction
# ---------------------------------------------------------------------------


def _fill_hand_features(
    det,
    go_all: np.ndarray,
    hp_all: np.ndarray,
    person_id: int | None = None,
) -> np.ndarray:
    """Fill a ``(T, 2, 96)`` hand-feature array from WiLoR MANO params.

    Slot 0 = left, slot 1 = right (keyed on ``handedness``); each hand is
    ``hand_pose (15 x 6D) + global_orient (6D)``.  The first valid detection per
    hand-side per frame wins; later duplicates are ignored.

    When ``person_id`` is given, only detections whose ``det.person_id`` matches
    contribute — this lets a multi-person WiLoR H5 (carrying a ``person_id``
    dataset written by :func:`sltk.tracking.write_person_ids`) be split per
    person without an NLF companion.  ``person_id=None`` uses every detection
    (single-person path).
    """
    T = det.num_frames
    features = np.zeros((T, 2, 96), dtype=np.float32)
    filter_pid = person_id is not None and det.person_id is not None

    for t in range(T):
        filled: set[int] = set()
        for d in range(det.num_detections):
            if not det.valid[t, d]:
                continue
            if filter_pid and int(det.person_id[t, d]) != person_id:
                continue
            slot = int(det.handedness[t, d])
            if slot not in (0, 1) or slot in filled:
                continue
            filled.add(slot)
            go_6d = matrix_to_rotation_6d(go_all[t, d].squeeze(0))
            hp_6d = matrix_to_rotation_6d(hp_all[t, d].reshape(15, 3, 3)).reshape(15, 6)
            features[t, slot] = np.concatenate([hp_6d.reshape(-1), go_6d])

    return features


def h5_to_features(file_path: Path, person_id: int | None = None) -> torch.Tensor:
    """Convert a WiLoR H5 file to a 192-dim feature tensor (per frame, 2 hands).

    Reads through the unified detection reader, so it works on both the
    canonical dense schema and every legacy WiLoR layout (flat ``img_idx`` or
    sparse ``frame_idx``). The two-hand layout is slot 0 = left, slot 1 = right
    (keyed on the ``handedness`` flag), each hand 96 dims = hand_pose (15 x 6D)
    + global_orient (6D). Frames/hands with no detection stay zero.

    Args:
        file_path: Path to the .h5 file.
        person_id: When set, keep only hand detections tagged with this
            ``person_id`` (requires a ``person_id`` dataset in the H5).  Used by
            :func:`h5_to_features_multi_person_wilor` to build one tensor per
            person.  ``None`` (default) uses every detection.

    Returns:
        Tensor of shape ``(num_frames, 192)``.
    """
    from sltk.io.detections import load_detections

    det = load_detections(Path(file_path))
    num_frames = det.num_frames

    go_all = det.params.get("mano/global_orient")  # (T, D, 1, 3, 3)
    hp_all = det.params.get("mano/hand_pose")  # (T, D, 15, 3, 3)
    if go_all is None or hp_all is None or det.handedness is None:
        logger.warning(
            "%s has no MANO/handedness data (likely zero hand detections); "
            "segmentation features will be all zeros.",
            file_path,
        )
        return torch.zeros((num_frames, 192), dtype=torch.float32)

    features = _fill_hand_features(det, go_all, hp_all, person_id=person_id)
    return torch.tensor(features, dtype=torch.float32).reshape(num_frames, -1)


def h5_to_features_multi_person_wilor(
    wilor_path: Path,
    select_primary: bool = True,
) -> dict[str, torch.Tensor]:
    """Build per-person 192-dim features from a WiLoR H5 that carries person_id.

    This is the WiLoR-only counterpart to :func:`h5_to_features_multi_person`:
    it needs **no** NLF companion because it reads the ``person_id`` dataset
    written back by :func:`sltk.tracking.write_person_ids` (from
    :func:`sltk.tracking.match_wilor_hands`).  Hands tagged ``-1`` (unmatched)
    are dropped.

    Return contract matches :func:`h5_to_features_multi_person`:

    * ``{"": tensor}`` when the file has no ``person_id``, only one person, or
      ``select_primary=True`` with multiple persons (primary signer only).
    * ``{"__person_0": t0, "__person_1": t1, ...}`` when ``select_primary=False``
      and multiple persons are present, person_ids left-to-right.

    Args:
        wilor_path: WiLoR hand-pose H5 file (ideally patched with ``person_id``).
        select_primary: Return only the primary signer when multiple persons are
            present.  The primary is taken from the ``primary_person_id`` H5
            attr, falling back to the lowest (leftmost) person_id.
    """
    from sltk.io.detections import load_detections

    wilor_path = Path(wilor_path)
    det = load_detections(wilor_path)
    T = det.num_frames

    go_all = det.params.get("mano/global_orient")
    hp_all = det.params.get("mano/hand_pose")
    if go_all is None or hp_all is None or det.handedness is None:
        logger.warning("%s has no MANO/handedness data; returning zero features.", wilor_path.name)
        return {"": torch.zeros((T, 192), dtype=torch.float32)}

    # No per-detection person tags → nothing to split on; single-person result.
    if det.person_id is None:
        return {"": h5_to_features(wilor_path)}

    pids = sorted(int(p) for p in np.unique(det.person_id) if p >= 0)
    if len(pids) <= 1:
        # 0 persons (all unmatched) or 1 person → single-person tensor, but still
        # honour the person filter so unmatched hands don't leak in.
        only = pids[0] if pids else None
        feat = _fill_hand_features(det, go_all, hp_all, person_id=only)
        return {"": torch.tensor(feat, dtype=torch.float32).reshape(T, -1)}

    if select_primary:
        primary = det.attrs.get("primary_person_id")
        primary_pid = int(primary) if primary is not None and int(primary) in pids else pids[0]
        feat = _fill_hand_features(det, go_all, hp_all, person_id=primary_pid)
        return {"": torch.tensor(feat, dtype=torch.float32).reshape(T, -1)}

    return {
        f"__person_{pid}": torch.tensor(
            _fill_hand_features(det, go_all, hp_all, person_id=pid), dtype=torch.float32
        ).reshape(T, -1)
        for pid in pids
    }


def load_h5_directory(dir_path: Path, recursive: bool = True) -> dict[str, torch.Tensor]:
    """Load all H5 files from a directory.

    Args:
        dir_path: Directory containing .h5 files.
        recursive: Whether to search subdirectories.

    Returns:
        Dict mapping video name (stem) to feature tensor ``(N, 192)``.
    """
    dir_path = Path(dir_path)
    pattern = "**/*.h5" if recursive else "*.h5"
    h5_files = sorted(dir_path.glob(pattern))

    result = {}
    for h5_path in h5_files:
        try:
            features = h5_to_features(h5_path)
            result[h5_path.stem] = features
        except Exception as e:
            logger.warning("Error processing %s: %s", h5_path.name, e)

    return result
