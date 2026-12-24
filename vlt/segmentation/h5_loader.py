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

# Warn about an untagged file when more than this fraction of frames has more
# than two hands: the extra hands are usually other people's.
_EXTRA_HANDS_WARN_FRACTION = 0.01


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
    Person identity is established by :func:`~vlt.tracking.track_persons`:
    slots active in ≥5 % of frames are kept, then sorted left-to-right so
    person_id 0 is always the leftmost signer.  Hands are then assigned with
    :func:`~vlt.tracking.match_wilor_hands`, so segmentation and a file tagged
    by :func:`~vlt.tracking.write_person_ids` keep the same hands.  Hands that
    match nobody are dropped, even when only one person is tracked.

    If the WiLoR file already has a ``person_id`` dataset (written by
    :func:`vlt.tracking.write_person_ids`), that assignment and its
    ``primary_person_id`` are used as they are, via
    :func:`h5_to_features_multi_person_wilor`, and the NLF file is not read.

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
    from vlt.io.detections import load_detections
    from vlt.tracking.person_tracker import match_wilor_hands, track_persons

    wilor_path = Path(wilor_path)
    nlf_path = Path(nlf_path)
    wilor_det = load_detections(wilor_path)

    # A WiLoR file already tagged by tracking.write_person_ids carries the
    # caller's assignment (and chosen signer); re-tracking would discard it.
    if wilor_det.person_id is not None:
        logger.info(
            "%s carries person_id; using its stored person assignment instead of %s.",
            wilor_path.name,
            nlf_path.name,
        )
        return h5_to_features_multi_person_wilor(wilor_path, select_primary=select_primary)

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

    if tracking.num_persons == 0:
        logger.warning(
            "%s: no person tracked in %s; using every hand.", wilor_path.name, nlf_path.name
        )
        return {"": h5_to_features(wilor_path)}

    pids = [t.person_id for t in tracking.tracks]

    if wilor_det.boxes is None:
        logger.warning(
            "%s: WiLoR H5 has no bounding boxes — cannot spatially assign hands.",
            wilor_path.name,
        )
        feat = h5_to_features(wilor_path)
        if select_primary or len(pids) == 1:
            return {"": feat}
        return {f"__person_{pid}": feat for pid in pids}

    go_all = wilor_det.params.get("mano/global_orient")  # (T, D_w, 1, 3, 3)
    hp_all = wilor_det.params.get("mano/hand_pose")  # (T, D_w, 15, 3, 3)

    if go_all is None or hp_all is None or wilor_det.handedness is None:
        logger.warning(
            "%s: WiLoR H5 has no MANO params; returning zero features.",
            wilor_path.name,
        )
        zero = torch.zeros((T, 192), dtype=torch.float32)
        if select_primary or len(pids) == 1:
            return {"": zero}
        return {f"__person_{pid}": zero for pid in pids}

    if nlf_det.keypoints_2d is None:
        logger.warning(
            "%s: NLF file has no 2D keypoints; falling back to body bbox "
            "containment for hand assignment.",
            nlf_path.name,
        )

    wilor_det.person_id = match_wilor_hands(wilor_det, nlf_det, tracking)
    return _split_by_person(
        wilor_det,
        go_all,
        hp_all,
        pids=pids,
        primary_pid=tracking.primary_person_id,
        select_primary=select_primary,
        name=wilor_path.name,
    )


def _split_by_person(
    det,
    go_all: np.ndarray,
    hp_all: np.ndarray,
    pids: list[int],
    primary_pid: int | None,
    select_primary: bool,
    name: str,
) -> dict[str, torch.Tensor]:
    """Build the feature dict from a WiLoR detection tagged with ``person_id``.

    Only hands tagged with the chosen person are used; ``-1`` (unmatched) hands
    are never used.  ``pids`` lists the people, left to right.  With
    ``select_primary=True`` the output is ``primary_pid``'s hands (the leftmost
    person when ``primary_pid`` is None), even if that person has no hands.
    """
    T = det.num_frames

    def build(pid: int) -> torch.Tensor:
        feat = _fill_hand_features(det, go_all, hp_all, person_id=pid)
        return torch.tensor(feat, dtype=torch.float32).reshape(T, -1)

    if select_primary or len(pids) <= 1:
        target = primary_pid if select_primary and primary_pid is not None else None
        if target is None and pids:
            target = pids[0]
        if target is None:
            logger.warning("%s: no hand belongs to a person; features will be all zeros.", name)
            return {"": torch.zeros((T, 192), dtype=torch.float32)}
        if not np.any(det.valid & (det.person_id == target)):
            logger.warning(
                "%s: person %d has no matched hands; features will be all zeros.", name, target
            )
        return {"": build(target)}

    return {f"__person_{pid}": build(pid) for pid in pids}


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
    dataset written by :func:`vlt.tracking.write_person_ids`) be split per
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
    from vlt.io.detections import load_detections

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

    if person_id is None:
        _warn_extra_hands(det, Path(file_path).name)
    features = _fill_hand_features(det, go_all, hp_all, person_id=person_id)
    return torch.tensor(features, dtype=torch.float32).reshape(num_frames, -1)


def _warn_extra_hands(det, name: str) -> None:
    """Warn when many frames have more than two hands and nothing says whose they are."""
    if det.num_frames == 0 or det.handedness is None:
        return
    hands = det.valid & np.isin(det.handedness, (0, 1))
    if det.person_id is not None:
        hands &= det.person_id >= 0
    frac = float((hands.sum(axis=1) > 2).mean())
    if frac > _EXTRA_HANDS_WARN_FRACTION:
        logger.warning(
            "%s: %.1f%% of frames have more than two hands, probably from other people. "
            "Only the first hand of each side per frame is used, so the wrong hands can get "
            "in. Pass an NLF file or tag the hands with vlt.tracking.write_person_ids "
            "(see docs/tutorials/person_tracking.md).",
            name,
            100 * frac,
        )


def h5_to_features_multi_person_wilor(
    wilor_path: Path,
    select_primary: bool = True,
) -> dict[str, torch.Tensor]:
    """Build per-person 192-dim features from a WiLoR H5 that carries person_id.

    This is the WiLoR-only counterpart to :func:`h5_to_features_multi_person`:
    it needs **no** NLF companion because it reads the ``person_id`` dataset
    written back by :func:`vlt.tracking.write_person_ids` (from
    :func:`vlt.tracking.match_wilor_hands`).  Hands tagged ``-1`` (unmatched)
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
            attr, falling back to the lowest (leftmost) person_id when the attr
            is missing.  If the primary has no matched hands, the features are
            zero (with a warning) rather than another person's hands.
    """
    from vlt.io.detections import load_detections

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

    pids = sorted(int(p) for p in np.unique(det.person_id[det.valid]) if p >= 0)
    primary = det.attrs.get("primary_person_id")
    return _split_by_person(
        det,
        go_all,
        hp_all,
        pids=pids,
        primary_pid=int(primary) if primary is not None else None,
        select_primary=select_primary,
        name=wilor_path.name,
    )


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
