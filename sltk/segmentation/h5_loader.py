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

# SMPLX-55 joint indices for each hand.
# Layout: 0-21 body, 22-36 left hand, 37-51 right hand, 52-54 face.
# We include the wrist (20/21) so the bbox covers the full hand region.
_SMPLX_LEFT_HAND_IDXS: list[int] = [20] + list(range(22, 37))   # wrist + 15 finger joints
_SMPLX_RIGHT_HAND_IDXS: list[int] = [21] + list(range(37, 52))  # wrist + 15 finger joints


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
    return (float(box_xyxy[0]) + float(box_xyxy[2])) / 2, (float(box_xyxy[1]) + float(box_xyxy[3])) / 2


def _center_in_box(cx: float, cy: float, box: np.ndarray, padding: float = 0.0) -> bool:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = x2 - x1, y2 - y1
    return (x1 - padding * bw <= cx <= x2 + padding * bw and
            y1 - padding * bh <= cy <= y2 + padding * bh)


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
        kpts = kp2d_frame[p, idxs]          # (16, 2)  — wrist + 15 finger joints
        x1, y1 = float(kpts[:, 0].min()), float(kpts[:, 1].min())
        x2, y2 = float(kpts[:, 0].max()), float(kpts[:, 1].max())
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)  # guard against degenerate kpts
        if (x1 - kpt_bbox_padding * bw <= cx <= x2 + kpt_bbox_padding * bw and
                y1 - kpt_bbox_padding * bh <= cy <= y2 + kpt_bbox_padding * bh):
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
) -> dict[str, torch.Tensor]:
    """Build per-person 192-dim feature tensors, assigning WiLoR hands via NLF keypoints.

    Strategy
    --------
    For each WiLoR hand detection the function builds a bounding box from the
    matching person's NLF-projected wrist + finger keypoints (same side: left
    WiLoR hand → NLF left-hand keypoints).  The WiLoR hand is assigned to the
    person whose keypoint bbox contains the hand centre.  Hands that fall
    outside every person's hand region are **discarded** — no fallback
    assignment.

    If the NLF file has no 2D keypoints (rare legacy files) the function falls
    back to full-body bbox containment.

    Person identity
    ---------------
    A detection slot is treated as a real person only if it fires in ≥5 % of
    frames (``_PERSON_PRESENCE_THRESHOLD``), filtering transient YOLO false
    positives.

    Args:
        wilor_path: WiLoR hand-pose H5 file.
        nlf_path: NLF body H5 file for the same video.

    Returns:
        ``{"": tensor}`` for single-person videos (bare stem key, no suffix).
        ``{"__person_0": t0, "__person_1": t1, ...}`` for multi-person videos.
    """
    from sltk.io.detections import load_detections

    wilor_det = load_detections(wilor_path)
    nlf_det = load_detections(nlf_path)

    T = wilor_det.num_frames
    T_nlf = nlf_det.num_frames
    T_eff = min(T, T_nlf)

    if T != T_nlf:
        logger.warning(
            "%s vs %s: frame count mismatch (%d vs %d); processing %d frames.",
            wilor_path.name, nlf_path.name, T, T_nlf, T_eff,
        )

    # ---- Person slot filtering -----------------------------------------------
    valid_clip = nlf_det.valid[:T_eff]       # (T_eff, D_body)
    slot_rates = valid_clip.mean(axis=0)     # (D_body,) presence rate per slot
    avg_persons = float(valid_clip.sum(axis=1).mean())

    active_slots = [
        p for p in range(nlf_det.num_detections)
        if slot_rates[p] >= _PERSON_PRESENCE_THRESHOLD
    ]

    logger.info(
        "%s: avg %.2f persons/frame, %d persistent person(s) "
        "(slot presence rates: %s)",
        wilor_path.name,
        avg_persons,
        len(active_slots),
        ", ".join(f"slot{p}={slot_rates[p]:.2f}" for p in range(nlf_det.num_detections)),
    )

    if len(active_slots) <= 1:
        return {"": h5_to_features(wilor_path)}

    # ---- MANO params ---------------------------------------------------------
    if wilor_det.boxes is None:
        logger.warning(
            "%s: WiLoR H5 has no bounding boxes — cannot spatially assign "
            "hands; replicating shared features under each person suffix.",
            wilor_path.name,
        )
        feat = h5_to_features(wilor_path)
        return {f"__person_{p}": feat for p in active_slots}

    go_all = wilor_det.params.get("mano/global_orient")  # (T, D_w, 1, 3, 3)
    hp_all = wilor_det.params.get("mano/hand_pose")      # (T, D_w, 15, 3, 3)

    if go_all is None or hp_all is None or wilor_det.handedness is None:
        logger.warning(
            "%s: WiLoR H5 has no MANO params; returning zero features for all persons.",
            wilor_path.name,
        )
        zero = torch.zeros((T, 192), dtype=torch.float32)
        return {f"__person_{p}": zero for p in active_slots}

    # ---- Choose assignment strategy ------------------------------------------
    # Prefer NLF 2D keypoints (precise, side-aware).  Fall back to body bbox.
    kp2d = nlf_det.keypoints_2d  # (T, D_body, 55, 2) or None

    if kp2d is None:
        logger.warning(
            "%s: NLF file has no 2D keypoints; falling back to body bbox "
            "containment for hand assignment.",
            nlf_path.name,
        )

    # ---- Per-frame assignment ------------------------------------------------
    feat_arrays: dict[int, np.ndarray] = {
        p: np.zeros((T, 2, 96), dtype=np.float32) for p in active_slots
    }

    for t in range(T_eff):
        valid_p = nlf_det.valid[t]       # (D_body,) bool
        active_in_frame = [p for p in active_slots if valid_p[p]]
        if not active_in_frame:
            continue

        filled: dict[int, set[int]] = {p: set() for p in active_in_frame}

        for d in range(wilor_det.num_detections):
            if not wilor_det.valid[t, d]:
                continue
            hand_slot = int(wilor_det.handedness[t, d])
            if hand_slot not in (0, 1):
                continue

            if kp2d is not None:
                person = _find_person_for_hand(
                    wilor_det.boxes[t, d], hand_slot, kp2d[t], active_in_frame
                )
            else:
                person = _find_containing_person(
                    wilor_det.boxes[t, d], nlf_det.boxes[t], active_in_frame
                )

            if person is None or hand_slot in filled[person]:
                continue

            filled[person].add(hand_slot)
            go_6d = matrix_to_rotation_6d(go_all[t, d].squeeze(0))
            hp_6d = matrix_to_rotation_6d(hp_all[t, d].reshape(15, 3, 3)).reshape(15, 6)
            feat_arrays[person][t, hand_slot] = np.concatenate([hp_6d.reshape(-1), go_6d])

    return {
        f"__person_{p}": torch.tensor(feat_arrays[p], dtype=torch.float32).reshape(T, -1)
        for p in active_slots
    }


# ---------------------------------------------------------------------------
# Single-person feature extraction
# ---------------------------------------------------------------------------


def h5_to_features(file_path: Path) -> torch.Tensor:
    """Convert a WiLoR H5 file to a 192-dim feature tensor (per frame, 2 hands).

    Reads through the unified detection reader, so it works on both the
    canonical dense schema and every legacy WiLoR layout (flat ``img_idx`` or
    sparse ``frame_idx``). The two-hand layout is slot 0 = left, slot 1 = right
    (keyed on the ``handedness`` flag), each hand 96 dims = hand_pose (15 x 6D)
    + global_orient (6D). Frames/hands with no detection stay zero.

    Args:
        file_path: Path to the .h5 file.

    Returns:
        Tensor of shape ``(num_frames, 192)``.
    """
    from sltk.io.detections import load_detections

    det = load_detections(Path(file_path))
    num_frames = det.num_frames
    features = np.zeros((num_frames, 2, 96), dtype=np.float32)

    go_all = det.params.get("mano/global_orient")  # (T, D, 1, 3, 3)
    hp_all = det.params.get("mano/hand_pose")       # (T, D, 15, 3, 3)
    if go_all is None or hp_all is None or det.handedness is None:
        logger.warning(
            "%s has no MANO/handedness data (likely zero hand detections); "
            "segmentation features will be all zeros.",
            file_path,
        )
        return torch.zeros((num_frames, 192), dtype=torch.float32)

    for t in range(num_frames):
        filled: set[int] = set()
        for d in range(det.num_detections):
            if not det.valid[t, d]:
                continue
            slot = int(det.handedness[t, d])
            if slot not in (0, 1) or slot in filled:
                continue
            filled.add(slot)
            go_6d = matrix_to_rotation_6d(go_all[t, d].squeeze(0))
            hp_6d = matrix_to_rotation_6d(hp_all[t, d].reshape(15, 3, 3)).reshape(15, 6)
            features[t, slot] = np.concatenate([hp_6d.reshape(-1), go_6d])

    return torch.tensor(features, dtype=torch.float32).reshape(num_frames, -1)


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
