"""Person tracking: consistent left-to-right ID assignment and SMPL–WiLoR matching.

Three capabilities are provided:

1. **track_persons** — assigns stable, left-to-right person IDs from NLF body
   detections and optionally marks the signer closest to the frame centre as the
   *primary* person (default ``select_primary=True``).

2. **match_wilor_hands** — for each WiLoR hand detection, finds which tracked
   person it belongs to using side-aware 2D keypoint containment (or body bbox
   containment as fallback).  Returns a ``(T, D_w)`` int32 person-id array.

3. **write_person_ids** — patches an existing detection H5 file with a
   ``person_id`` dataset and, optionally, a ``primary_person_id`` attribute so
   downstream tools (segmentation, visualisation) can restore the tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from vlt._stability import experimental

if TYPE_CHECKING:  # avoid circular at runtime
    from vlt.io.detections import DetectionSequence

# Minimum fraction of frames a detection slot must be active to count as a
# real person (filters transient YOLO false positives).
_PERSON_PRESENCE_THRESHOLD = 0.05

# SMPL-X 55-joint indices for each hand side (wrist + 15 finger joints).
# Layout: 0-21 body, 22-36 left hand, 37-51 right hand, 52-54 face.
_SMPLX_LEFT_HAND_IDXS: list[int] = [20] + list(range(22, 37))
_SMPLX_RIGHT_HAND_IDXS: list[int] = [21] + list(range(37, 52))


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PersonTrack:
    """One tracked person, with a stable left-to-right person ID."""

    person_id: int  # 0 = leftmost signer, 1 = next, …
    slot_idx: int  # index into the NLF DetectionSequence D axis
    avg_x_center: float  # mean x centroid (pixels) over valid frames
    avg_y_center: float  # mean y centroid (pixels)
    presence_rate: float  # fraction of frames with a valid detection
    is_primary: bool = False  # True if closest to the frame centre


@dataclass
class PersonTrackingResult:
    """Tracking result for one video.

    ``tracks`` is always left-to-right ordered (person_id 0 = leftmost).
    ``slot_to_id[slot]`` maps an NLF detection-slot index to its person_id,
    or -1 if the slot was filtered out as noise.
    """

    tracks: list[PersonTrack]
    primary_person_id: int | None  # person_id of the most central signer
    slot_to_id: np.ndarray  # (D_nlf,) int32

    @property
    def num_persons(self) -> int:
        return len(self.tracks)

    @property
    def active_slots(self) -> list[int]:
        return [t.slot_idx for t in self.tracks]

    @property
    def primary_slot(self) -> int | None:
        """NLF slot index of the primary signer, or None."""
        if self.primary_person_id is None:
            return None
        for t in self.tracks:
            if t.person_id == self.primary_person_id:
                return t.slot_idx
        return None


# ---------------------------------------------------------------------------
# Core: left-to-right person tracking
# ---------------------------------------------------------------------------


@experimental
def track_persons(
    nlf_det: DetectionSequence,
    frame_width: int | None = None,
    frame_height: int | None = None,
    min_presence: float = _PERSON_PRESENCE_THRESHOLD,
    select_primary: bool = True,
) -> PersonTrackingResult:
    """Assign consistent left-to-right person IDs from NLF body detections.

    Detection slots active in fewer than ``min_presence`` of frames are
    discarded as noise (transient YOLO false positives).  The remaining
    *persistent* slots are sorted by their mean x-centroid across valid frames,
    so person_id 0 is always the leftmost signer.

    When ``select_primary=True`` and both ``frame_width`` and ``frame_height``
    are provided, the person whose centroid is closest to the frame centre is
    marked as the *primary* signer (``PersonTrack.is_primary = True``).

    If ``frame_width``/``frame_height`` are not given, the function tries to
    read them from ``nlf_det.attrs["resolution"]`` (stored as ``[H, W]``).

    Args:
        nlf_det: DetectionSequence loaded from an NLF H5 file.
        frame_width: Video frame width in pixels.
        frame_height: Video frame height in pixels.
        min_presence: Minimum per-slot presence rate (default 5 %).
        select_primary: If True, mark the person closest to the frame centre.

    Returns:
        :class:`PersonTrackingResult` with left-to-right ordered tracks.
    """
    T, D = nlf_det.valid.shape
    presence_rates = nlf_det.valid.mean(axis=0)  # (D,)
    persistent = np.where(presence_rates >= min_presence)[0]

    if len(persistent) == 0:
        return PersonTrackingResult(
            tracks=[],
            primary_person_id=None,
            slot_to_id=np.full(D, -1, dtype=np.int32),
        )

    # Try to read frame dims from H5 attrs if not supplied.
    if frame_width is None or frame_height is None:
        res = nlf_det.attrs.get("resolution")
        if res is not None:
            try:
                frame_height = int(res[0])
                frame_width = int(res[1])
            except (TypeError, IndexError, ValueError):
                pass

    # Compute per-slot centroids (averaged over valid frames only).
    slot_cx: list[float] = []
    slot_cy: list[float] = []
    for slot in persistent:
        valid_mask = nlf_det.valid[:, slot]  # (T,) bool
        if nlf_det.boxes is not None:
            bx = nlf_det.boxes[:, slot]  # (T, 4) xyxy
            cx = (bx[:, 0] + bx[:, 2]) / 2.0
            cy = (bx[:, 1] + bx[:, 3]) / 2.0
        elif nlf_det.keypoints_2d is not None:
            kp = nlf_det.keypoints_2d[:, slot]  # (T, K, 2)
            cx = kp[:, :, 0].mean(axis=1)
            cy = kp[:, :, 1].mean(axis=1)
        elif nlf_det.keypoints_3d is not None:
            kp3 = nlf_det.keypoints_3d[:, slot]  # (T, K, 3)
            cx = kp3[:, :, 0].mean(axis=1)
            cy = kp3[:, :, 1].mean(axis=1)
        else:
            # No spatial data — use slot index as x proxy so ordering is stable.
            slot_cx.append(float(slot))
            slot_cy.append(0.0)
            continue

        valid_cx = cx[valid_mask]
        valid_cy = cy[valid_mask]
        slot_cx.append(float(valid_cx.mean()) if len(valid_cx) > 0 else float(slot))
        slot_cy.append(float(valid_cy.mean()) if len(valid_cy) > 0 else 0.0)

    # Sort by x-centroid → left-to-right person IDs.
    sort_order = np.argsort(slot_cx)
    slot_to_id = np.full(D, -1, dtype=np.int32)
    tracks: list[PersonTrack] = []
    for new_id, idx in enumerate(sort_order):
        slot_id: int = int(persistent[idx])
        slot_to_id[slot_id] = new_id
        tracks.append(
            PersonTrack(
                person_id=new_id,
                slot_idx=slot_id,
                avg_x_center=slot_cx[idx],
                avg_y_center=slot_cy[idx],
                presence_rate=float(presence_rates[slot_id]),
            )
        )

    # Identify the primary signer (closest to frame centre).
    primary_id: int | None = None
    if select_primary and frame_width is not None and frame_height is not None and tracks:
        fc_x = frame_width / 2.0
        fc_y = frame_height / 2.0
        dists = [(t.avg_x_center - fc_x) ** 2 + (t.avg_y_center - fc_y) ** 2 for t in tracks]
        best = int(np.argmin(dists))
        tracks[best].is_primary = True
        primary_id = tracks[best].person_id

    return PersonTrackingResult(
        tracks=tracks,
        primary_person_id=primary_id,
        slot_to_id=slot_to_id,
    )


# ---------------------------------------------------------------------------
# Spatial matching helpers
# ---------------------------------------------------------------------------


def _find_person_for_hand(
    hand_box: np.ndarray,
    hand_side: int,
    kp2d_frame: np.ndarray | None,
    body_boxes_frame: np.ndarray | None,
    active_slots: list[int],
    kpt_bbox_padding: float = 0.35,
    body_bbox_padding: float = 0.15,
) -> int | None:
    """Return the NLF slot whose hand region contains the WiLoR hand centre.

    Side-aware: a WiLoR *left* hand is tested against the NLF left-hand
    keypoints of each candidate, never the right — preventing cross-assignment
    when two people's hands overlap.  When several people's regions contain the
    hand, the one whose region centre is nearest wins, so the result does not
    depend on the order of ``active_slots``.  Returns ``None`` if no match.

    Strategy (in preference order):
    1. NLF 2-D keypoints — build a padded bbox from wrist + finger joints.
    2. Full-body bounding box containment (when keypoints unavailable).
    """
    cx = (float(hand_box[0]) + float(hand_box[2])) / 2
    cy = (float(hand_box[1]) + float(hand_box[3])) / 2

    regions: list[tuple[int, float, float, float, float, float]] = []
    if kp2d_frame is not None:
        idxs = _SMPLX_LEFT_HAND_IDXS if hand_side == 0 else _SMPLX_RIGHT_HAND_IDXS
        for p in active_slots:
            kpts = kp2d_frame[p, idxs]  # (16, 2)
            x1, y1 = float(kpts[:, 0].min()), float(kpts[:, 1].min())
            x2, y2 = float(kpts[:, 0].max()), float(kpts[:, 1].max())
            regions.append((p, x1, y1, max(x2 - x1, 1.0), max(y2 - y1, 1.0), kpt_bbox_padding))
    elif body_boxes_frame is not None:
        for p in active_slots:
            x1, y1, x2, y2 = (float(v) for v in body_boxes_frame[p][:4])
            regions.append((p, x1, y1, x2 - x1, y2 - y1, body_bbox_padding))

    best: int | None = None
    best_dist = float("inf")
    for p, x1, y1, bw, bh, pad in regions:
        if x1 - pad * bw <= cx <= x1 + bw + pad * bw and y1 - pad * bh <= cy <= y1 + bh + pad * bh:
            dist = (cx - (x1 + bw / 2)) ** 2 + (cy - (y1 + bh / 2)) ** 2
            if dist < best_dist:
                best, best_dist = p, dist
    return best


# ---------------------------------------------------------------------------
# SMPL-WiLoR matching
# ---------------------------------------------------------------------------


@experimental
def match_wilor_hands(
    wilor_det: DetectionSequence,
    nlf_det: DetectionSequence,
    tracking: PersonTrackingResult,
) -> np.ndarray:
    """Assign a person_id to every WiLoR hand detection.

    Uses side-aware 2D-keypoint containment (or body bbox as fallback) to find
    which tracked NLF person each WiLoR hand belongs to.

    Args:
        wilor_det: DetectionSequence from a WiLoR H5 file.
        nlf_det: DetectionSequence from the corresponding NLF H5 file.
        tracking: Result of :func:`track_persons` on ``nlf_det``.

    Returns:
        ``(T_wilor, D_wilor)`` int32 array.  -1 means unmatched.
    """
    T_w = wilor_det.num_frames
    T_n = nlf_det.num_frames
    T_eff = min(T_w, T_n)
    D_w = wilor_det.num_detections

    result = np.full((T_w, D_w), -1, dtype=np.int32)

    if wilor_det.boxes is None or wilor_det.handedness is None:
        return result

    active_slots = tracking.active_slots
    slot_to_id = tracking.slot_to_id
    kp2d = nlf_det.keypoints_2d  # (T, D_b, 55, 2) or None

    for t in range(T_eff):
        active_in_frame = [s for s in active_slots if nlf_det.valid[t, s]]
        if not active_in_frame:
            continue
        filled: dict[int, set[int]] = {s: set() for s in active_in_frame}

        for d in range(D_w):
            if not wilor_det.valid[t, d]:
                continue
            hand_side = int(wilor_det.handedness[t, d])
            if hand_side not in (0, 1):
                continue

            slot = _find_person_for_hand(
                wilor_det.boxes[t, d],
                hand_side,
                kp2d[t] if kp2d is not None else None,
                nlf_det.boxes[t] if nlf_det.boxes is not None else None,
                active_in_frame,
            )
            if slot is not None and hand_side not in filled[slot]:
                filled[slot].add(hand_side)
                result[t, d] = int(slot_to_id[slot])

    return result


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------


@experimental
def write_person_ids(
    h5_path: Path,
    person_id: np.ndarray,
    primary_person_id: int | None = None,
    compress: bool = True,
) -> None:
    """Patch an existing detection H5 file with a ``person_id`` dataset.

    Opens the file in append mode so all other datasets are preserved.
    If ``person_id`` already exists it is replaced.  ``primary_person_id``
    is stored as an H5 attribute so downstream visualisation can select the
    right person without re-running tracking.

    Args:
        h5_path: Path to the detection H5 file.
        person_id: ``(T, D)`` int32 array — shape must match the file.
        primary_person_id: person_id of the primary signer (closest to centre).
        compress: Apply LZ4/gzip compression (default True).
    """
    import h5py

    try:
        from vlt.io.detections import _compression_kwargs

        ck = _compression_kwargs(compress)
    except ImportError:
        ck = {"compression": "gzip", "compression_opts": 4}

    arr = np.asarray(person_id, dtype=np.int32)
    with h5py.File(str(h5_path), "a") as f:
        if "person_id" in f:
            del f["person_id"]
        f.create_dataset("person_id", data=arr, **ck)
        if primary_person_id is not None:
            f.attrs["primary_person_id"] = int(primary_person_id)
