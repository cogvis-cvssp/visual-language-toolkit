"""Adapters to convert VLTK-format H5 files to the optimizer's expected input format.

Each loader function reads a VLTK extractor H5 and returns a dict compatible
with the SMPLFX optimisation pipeline (``reoptimize_smplfx.py`` conventions).
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401 – required for compressed datasets
import numpy as np
import torch

logger = logging.getLogger(__name__)


from sltk.io.detections import open_legacy_h5 as _open_for_fitting
from sltk.io.detections import select_teaser_group as _select_teaser_group

# ---------------------------------------------------------------------------
# TEASER (face_teaser.h5) – nearly identical to original readH5FileFLAME
# ---------------------------------------------------------------------------


def load_teaser_for_fitting(
    h5_path: str | Path,
    median_shape: bool = True,
    jaw_pose: str = "euler",
    conv: str = "ZYX",
    person: str | int = "largest",
) -> dict:
    """Load TEASER FLAME H5 in the format expected by the optimizer.

    Args:
        h5_path: Path to ``face_teaser.h5``.
        median_shape: Collapse shape to a single median vector.
        jaw_pose: Target rotation format for jaw_pose (``'axis'`` or ``'euler'``).
        conv: Euler angle convention when ``jaw_pose='euler'``.
        person: Which person to fit when TEASER wrote a multi-person file
            (``save_all_bbox=True`` nests one group per detection). ``"largest"``
            (default) takes the longest track (the signer); an ``int`` selects a
            specific track ranked largest-first. Ignored for flat single-person
            files.

    Returns:
        Dict with keys ``cam``, ``pose_params``, ``successful_frames``,
        ``flame`` (sub-dict with ``shape``, ``expression``, ``jaw_pose``,
        ``eyelid_params``), and optionally ``kpts_2d`` / ``boxes``.
    """
    from .maths_utils import axis_to_euler_pytorch3d

    h5_path = str(h5_path)
    out: dict = {}

    with _open_for_fitting(h5_path) as hf:
        out["meta"] = {k: hf.attrs[k] for k in hf.attrs.keys()}

        src = _select_teaser_group(hf, person)

        for name in ("cam", "pose_params", "successful_frames"):
            assert name in src, f"Missing dataset: {name}"
            out[name] = src[name][()]

        if "kpts_2d" in src:
            out["kpts_2d"] = torch.FloatTensor(src["kpts_2d"][()])
        else:
            out["boxes"] = src["boxes"][()]
            out["boxes_scores"] = src["boxes_scores"][()]

        assert "flame" in src, "Missing group: flame"
        out["flame"] = {}
        for name in ("shape", "expression", "jaw_pose", "eyelid_params"):
            assert name in src["flame"], f"Missing dataset in flame group: {name}"
            out["flame"][name] = torch.FloatTensor(src["flame"][name][()])

    if median_shape:
        out["flame"]["shape"] = out["flame"]["shape"].median(0).values[None]

    assert len(out["successful_frames"]) == out["pose_params"].shape[0]

    if jaw_pose == "axis":
        pass
    elif jaw_pose == "euler":
        out["flame"]["jaw_pose"] = axis_to_euler_pytorch3d(out["flame"]["jaw_pose"], conv).squeeze(
            1
        )
    else:
        raise NotImplementedError(f"Unsupported jaw_pose format: {jaw_pose}")

    return out


# ---------------------------------------------------------------------------
# NLF (body_nlf.h5) – adapts VLTK keys to optimizer expectations
# ---------------------------------------------------------------------------


def _nlf_num_detections(smplx_raw: dict) -> int:
    """Number of per-detection rows in the NLF SMPL-X arrays."""
    for key in ("body_pose", "global_orient", "betas", "trans"):
        if key in smplx_raw:
            return int(np.asarray(smplx_raw[key]).shape[0])
    for value in smplx_raw.values():
        return int(np.asarray(value).shape[0])
    return 0


def _nlf_detection_frames(img_idx, num_det: int) -> np.ndarray:
    """Map each detection row to its source frame index.

    Supports the flat per-detection layout written by the NLF processor
    (``img_idx`` shape ``(N_det,)``) and the CSR ``[start, count]`` layout
    for robustness.  Returns a ``(N_det,)`` int array of frame indices.
    """
    if img_idx is None:
        return np.arange(num_det, dtype=np.int64)
    arr = np.asarray(img_idx)
    if arr.ndim == 1:
        return arr.astype(np.int64)
    frames = np.zeros(num_det, dtype=np.int64)
    for frame, row in enumerate(arr):
        start, count = int(row[0]), int(row[1])
        frames[start : start + count] = frame
    return frames


def _bbox_areas(boxes) -> np.ndarray | None:
    """Return per-detection bbox areas from ``[x1, y1, x2, y2, ...]`` boxes."""
    if boxes is None:
        return None
    b = np.asarray(boxes)
    if b.ndim != 2 or b.shape[1] < 4:
        return None
    w = np.clip(b[:, 2] - b[:, 0], 0.0, None)
    h = np.clip(b[:, 3] - b[:, 1], 0.0, None)
    return w * h


def _nlf_choose_per_frame(
    det_frames: np.ndarray,
    boxes,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick one detection per frame, preferring the largest bbox (the signer).

    Returns ``(chosen, success)`` where ``chosen[f]`` is the detection row to
    use for frame ``f`` (``-1`` when no person was detected) and ``success`` is
    the corresponding boolean mask.  With no boxes available it is first-wins.
    """
    chosen = np.full(num_frames, -1, dtype=np.int64)
    best = np.full(num_frames, -np.inf)
    areas = _bbox_areas(boxes)
    for det_i, frame in enumerate(det_frames):
        frame = int(frame)
        if not (0 <= frame < num_frames):
            continue
        score = float(areas[det_i]) if areas is not None else 0.0
        if score > best[frame]:
            best[frame] = score
            chosen[frame] = det_i
    return chosen, chosen >= 0


def _fill_gaps(chosen: np.ndarray) -> np.ndarray:
    """Forward- then backward-fill ``-1`` gaps with the nearest valid index.

    Frames with no detection borrow their neighbour's pose so the optimiser
    starts from a smooth init; the separate ``success`` mask records which
    frames were genuinely detected.  Returns ``-1`` only if every entry was.
    """
    filled = chosen.copy()
    last = -1
    for f in range(len(filled)):
        if filled[f] >= 0:
            last = filled[f]
        elif last >= 0:
            filled[f] = last
    nxt = -1
    for f in range(len(filled) - 1, -1, -1):
        if filled[f] >= 0:
            nxt = filled[f]
        elif nxt >= 0:
            filled[f] = nxt
    return filled


def _box_confidences(boxes) -> np.ndarray | None:
    """Per-detection confidence from the 5th box column, if present."""
    if boxes is None:
        return None
    b = np.asarray(boxes)
    if b.ndim != 2 or b.shape[1] < 5:
        return None
    return b[:, 4].astype(float)


def _normalize_xyxy(boxes) -> np.ndarray:
    """Return ``(N, 4)`` boxes with ``x1<=x2, y1<=y2`` (NLF can emit flipped boxes)."""
    b = np.asarray(boxes, dtype=float)[:, :4]
    x1 = np.minimum(b[:, 0], b[:, 2])
    x2 = np.maximum(b[:, 0], b[:, 2])
    y1 = np.minimum(b[:, 1], b[:, 3])
    y2 = np.maximum(b[:, 1], b[:, 3])
    return np.stack([x1, y1, x2, y2], axis=1)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two normalized ``[x1, y1, x2, y2]`` boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _choose_by_score(
    det_frames: np.ndarray,
    scores: np.ndarray,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick, per frame, the detection with the highest ``scores`` value."""
    chosen = np.full(num_frames, -1, dtype=np.int64)
    best = np.full(num_frames, -np.inf)
    for det_i, frame in enumerate(det_frames):
        frame = int(frame)
        if not (0 <= frame < num_frames):
            continue
        if scores[det_i] > best[frame]:
            best[frame] = scores[det_i]
            chosen[frame] = det_i
    return chosen, chosen >= 0


def _build_person_tracks(
    det_frames: np.ndarray,
    boxes,
    num_frames: int,
    iou_thresh: float = 0.3,
    max_gap: int = 15,
) -> list[dict[int, int]]:
    """Group per-detection rows into consistent person tracks across frames.

    Greedy bbox-IoU linking: each frame's detections are matched to the most
    recently seen active track (within ``max_gap`` frames) above ``iou_thresh``;
    unmatched detections start new tracks.  Returns a list of tracks, each a
    ``{frame_index: detection_row}`` mapping.  This is what lets a caller pick a
    specific signer (a track) rather than the per-frame largest box.
    """
    if boxes is None:
        # No geometry to track on; assume a single person (first det per frame).
        track: dict[int, int] = {}
        for frame in range(num_frames):
            dets = np.where(det_frames == frame)[0]
            if len(dets):
                track[int(frame)] = int(dets[0])
        return [track] if track else []

    nb = _normalize_xyxy(boxes)
    tracks: list[dict] = []  # each: {"dets": {frame: det}, "last_frame", "last_box"}
    for frame in range(num_frames):
        dets = [int(d) for d in np.where(det_frames == frame)[0]]
        if not dets:
            continue
        active = [t for t in tracks if frame - t["last_frame"] <= max_gap]
        candidates = sorted(
            ((_iou(t["last_box"], nb[d]), ti, d) for ti, t in enumerate(active) for d in dets),
            key=lambda c: c[0],
            reverse=True,
        )
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for iou, ti, d in candidates:
            if iou < iou_thresh:
                break
            if ti in matched_tracks or d in matched_dets:
                continue
            t = active[ti]
            t["dets"][frame] = d
            t["last_frame"] = frame
            t["last_box"] = nb[d]
            matched_tracks.add(ti)
            matched_dets.add(d)

        # Second pass: link leftovers by centroid proximity.  Degenerate /
        # jittery boxes (common at low detection confidence) can momentarily
        # drop below the IoU gate even though the person is stationary; their
        # centroid stays put, so this keeps the track from fragmenting.
        leftover_dets = [d for d in dets if d not in matched_dets]
        leftover_tracks = [ti for ti in range(len(active)) if ti not in matched_tracks]
        if leftover_dets and leftover_tracks:
            cents = {d: ((nb[d, 0] + nb[d, 2]) / 2, (nb[d, 1] + nb[d, 3]) / 2) for d in dets}
            dist_cands = []
            for ti in leftover_tracks:
                lb = active[ti]["last_box"]
                tc = ((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2)
                gate = 0.5 * max(lb[2] - lb[0], lb[3] - lb[1], 1.0)
                for d in leftover_dets:
                    dist = float(np.hypot(cents[d][0] - tc[0], cents[d][1] - tc[1]))
                    if dist <= gate:
                        dist_cands.append((dist, ti, d))
            for _dist, ti, d in sorted(dist_cands, key=lambda c: c[0]):
                if ti in matched_tracks or d in matched_dets:
                    continue
                t = active[ti]
                t["dets"][frame] = d
                t["last_frame"] = frame
                t["last_box"] = nb[d]
                matched_tracks.add(ti)
                matched_dets.add(d)

        for d in dets:
            if d not in matched_dets:
                tracks.append({"dets": {frame: d}, "last_frame": frame, "last_box": nb[d]})
    return [t["dets"] for t in tracks]


def _rank_tracks(tracks: list[dict[int, int]], boxes) -> list[dict[int, int]]:
    """Order tracks by descending median bbox area (largest signer first)."""
    areas = _bbox_areas(boxes)

    def _median_area(track: dict[int, int]) -> float:
        if areas is None:
            return float(len(track))
        return float(np.median([areas[d] for d in track.values()])) if track else 0.0

    return sorted(tracks, key=_median_area, reverse=True)


def summarize_nlf_persons(h5_path: str | Path) -> list[dict]:
    """Enumerate the people NLF detected in a body H5, ranked largest-first.

    Use this to decide which ``person`` index to pass to
    :func:`load_nlf_for_fitting` (or ``SMPLFXFittingConfig.nlf_person``).

    Returns:
        One dict per tracked person with ``person`` (rank index), ``num_frames``
        present, ``coverage`` (fraction of frames), ``median_area``,
        ``mean_confidence``, ``centroid`` ``(x, y)``, and ``first/last_frame``.
    """
    with _open_for_fitting(h5_path) as hf:
        num_frames = int(hf.attrs.get("num_frames", 0))
        smplx_raw = {k: hf["smplx"][k][()] for k in hf["smplx"].keys()} if "smplx" in hf else {}
        img_idx = hf["img_idx"][()] if "img_idx" in hf else None
        boxes = hf["boxes"][()] if "boxes" in hf else None

    num_det = _nlf_num_detections(smplx_raw)
    det_frames = _nlf_detection_frames(img_idx, num_det)
    if num_frames <= 0:
        num_frames = int(det_frames.max()) + 1 if num_det > 0 else 0

    ranked = _rank_tracks(_build_person_tracks(det_frames, boxes, num_frames), boxes)
    areas = _bbox_areas(boxes)
    conf = _box_confidences(boxes)
    nb = _normalize_xyxy(boxes) if boxes is not None else None

    summary: list[dict] = []
    for i, track in enumerate(ranked):
        frames = sorted(track.keys())
        dets = list(track.values())
        centroid = (None, None)
        if nb is not None and dets:
            centroid = (
                float(np.mean([(nb[d, 0] + nb[d, 2]) / 2 for d in dets])),
                float(np.mean([(nb[d, 1] + nb[d, 3]) / 2 for d in dets])),
            )
        summary.append(
            {
                "person": i,
                "num_frames": len(frames),
                "coverage": len(frames) / num_frames if num_frames else 0.0,
                "median_area": (
                    float(np.median([areas[d] for d in dets]))
                    if areas is not None and dets
                    else None
                ),
                "mean_confidence": (
                    float(np.mean([conf[d] for d in dets])) if conf is not None and dets else None
                ),
                "centroid": centroid,
                "first_frame": frames[0] if frames else None,
                "last_frame": frames[-1] if frames else None,
            }
        )
    return summary


def _select_nlf_person(
    det_frames: np.ndarray,
    boxes,
    num_frames: int,
    person: str | int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve the ``person`` selector to a per-frame ``(chosen, success)``.

    - ``"largest"`` (default): per-frame largest bbox (robust to junk/false
      positives, which tend to be small or degenerate).
    - ``"confidence"``: per-frame highest detection confidence.
    - ``int``: a specific tracked person, ranked largest-first (see
      :func:`summarize_nlf_persons`); the person is followed across frames.
    """
    if isinstance(person, bool):  # guard: bool is an int subclass
        raise ValueError(f"Unsupported NLF person selector: {person!r}")

    if isinstance(person, str):
        if person in ("largest", "auto"):
            return _nlf_choose_per_frame(det_frames, boxes, num_frames)
        if person == "confidence":
            conf = _box_confidences(boxes)
            if conf is None:
                logger.warning("NLF boxes have no confidence column; falling back to largest bbox.")
                return _nlf_choose_per_frame(det_frames, boxes, num_frames)
            return _choose_by_score(det_frames, conf, num_frames)
        raise ValueError(f"Unsupported NLF person selector: {person!r}")

    if isinstance(person, (int, np.integer)):
        ranked = _rank_tracks(_build_person_tracks(det_frames, boxes, num_frames), boxes)
        if not ranked:
            return np.full(num_frames, -1, dtype=np.int64), np.zeros(num_frames, dtype=bool)
        idx = int(person)
        if idx < 0 or idx >= len(ranked):
            logger.warning(
                "NLF person index %d out of range (%d tracked); using person 0 (largest).",
                idx,
                len(ranked),
            )
            idx = 0
        chosen = np.full(num_frames, -1, dtype=np.int64)
        for frame, det_i in ranked[idx].items():
            chosen[frame] = det_i
        return chosen, chosen >= 0

    raise ValueError(f"Unsupported NLF person selector: {person!r}")


def load_nlf_for_fitting(
    h5_path: str | Path,
    angle_format: str = "euler",
    conv: str = "ZYX",
    person: str | int = "largest",
) -> dict:
    """Load NLF SMPL-X H5 in the format expected by the optimizer.

    The NLF processor writes **one row per detection** (sparse): frames with
    no person are absent and frames with multiple persons appear more than
    once, keyed by ``img_idx``.  Every other modality (RTMPose, WiLoR after
    densification, TEASER) is frame-dense and indexed by total video frame
    count, so this loader scatters the per-detection params back into a dense
    ``(num_frames, ...)`` layout — otherwise body params silently desync from
    the hands/face whenever NLF drops or doubles a frame.

    Key differences from the original ``h5_load_smpl``:
    - VLTK uses ``img_idx`` (not ``frame_idx``) and ``trans`` (not ``transl``).
    - VLTK does not write an ``_attrs`` group; metadata is in HDF5 attributes.

    Args:
        h5_path: Path to ``body_nlf.h5``.
        angle_format: Rotation representation (``'euler'``, ``'axis'``, ``'6d'``, ``'mat'``).
        conv: Euler angle convention.
        person: Which detected person to fit when NLF finds more than one.
            ``"largest"`` (default) takes the largest bbox per frame;
            ``"confidence"`` takes the highest-confidence detection per frame;
            an ``int`` selects a specific tracked person ranked largest-first
            (see :func:`summarize_nlf_persons` to enumerate the options).

    Returns:
        Wrapper dict with ``smplx`` sub-dict, ``_attrs``, ``frame_idx``, a
        per-frame ``nlf_success`` mask, and ``num_frames`` equal to the dense
        video frame count.
    """
    with _open_for_fitting(h5_path) as hf:
        attrs = {k: v for k, v in hf.attrs.items()}

        if "smplx" not in hf:
            raise ValueError(f"NLF H5 missing 'smplx' group: {h5_path}")
        smplx_raw: dict = {key: hf["smplx"][key][()] for key in hf["smplx"].keys()}

        if "img_idx" in hf:
            img_idx = hf["img_idx"][()]
        elif "frame_idx" in hf:
            img_idx = hf["frame_idx"][()]
        else:
            img_idx = None

        boxes = hf["boxes"][()] if "boxes" in hf else None

        extra_raw: dict = {}
        for key in ("joints2d", "joints3d", "joint_uncertainties"):
            if key in hf:
                extra_raw[key] = hf[key][()]

    # ---- Scatter per-detection rows into a dense per-frame layout ----
    num_det = _nlf_num_detections(smplx_raw)
    det_frames = _nlf_detection_frames(img_idx, num_det)

    num_frames = int(attrs["num_frames"]) if "num_frames" in attrs else 0
    if num_frames <= 0:
        num_frames = int(det_frames.max()) + 1 if num_det > 0 else 0

    chosen, success = _select_nlf_person(det_frames, boxes, num_frames, person)
    filled = _fill_gaps(chosen)
    n_missing = int((~success).sum())
    if n_missing:
        logger.warning(
            "NLF body (person=%r): %d/%d frames had no usable detection in %s; "
            "filling from nearest neighbour (body init may be approximate).",
            person,
            n_missing,
            num_frames,
            h5_path,
        )

    def _densify(arr: np.ndarray) -> np.ndarray:
        dense_shape = (num_frames,) + arr.shape[1:]
        if num_det == 0 or np.all(filled < 0):
            return np.zeros(dense_shape, dtype=arr.dtype)
        idx = np.where(filled >= 0, filled, 0)
        dense = arr[idx]
        if np.any(filled < 0):
            dense[filled < 0] = 0
        return dense

    smplx_data: dict = {key: _densify(val) for key, val in smplx_raw.items()}
    extra: dict = {key: _densify(val) for key, val in extra_raw.items()}

    # Convert angular keys (now operating on dense per-frame arrays)
    angular_keys = [
        "body_pose",
        "global_orient",
        "left_hand_pose",
        "right_hand_pose",
        "jaw_pose",
        "leye_pose",
        "reye_pose",
    ]
    for akey in angular_keys:
        if akey not in smplx_data:
            continue
        raw = torch.from_numpy(smplx_data[akey]).float()
        # pytorch3d / maths_utils are only needed for the rotation conversions,
        # so import them lazily per-branch (the 'axis' path needs neither).
        if angle_format == "axis":
            smplx_data[akey] = raw.reshape(len(raw), -1)
        elif angle_format == "6d":
            from .maths_utils import axis_to_6d_pytorch3d

            smplx_data[akey] = axis_to_6d_pytorch3d(raw).reshape(len(raw), -1)
        elif angle_format == "euler":
            from .maths_utils import axis_to_euler_pytorch3d

            smplx_data[akey] = axis_to_euler_pytorch3d(raw, conv).reshape(len(raw), -1)
        elif angle_format == "mat":
            from .utils import axis_angle_to_matrix

            smplx_data[akey] = axis_angle_to_matrix(
                raw.reshape(len(raw), -1, 3)
            ).flatten(1, -1)
        else:
            raise NotImplementedError(f"Unsupported angle_format: {angle_format}")

    # Ensure float32 tensors
    for key in list(smplx_data.keys()):
        v = smplx_data[key]
        if not torch.is_tensor(v):
            smplx_data[key] = torch.from_numpy(v).float()

    # Rename trans → transl (optimizer expects 'transl')
    if "trans" in smplx_data and "transl" not in smplx_data:
        smplx_data["transl"] = smplx_data.pop("trans")

    data = {
        "smplx": smplx_data,
        "_attrs": attrs,
        "frame_idx": np.arange(num_frames, dtype=np.int64),
        "nlf_success": success,
        **extra,
    }

    class _Container:
        """Minimal container mimicking H5Features."""

        pass

    result = _Container()
    result.data = data
    result.meta = attrs
    result.num_frames = num_frames
    return result


# ---------------------------------------------------------------------------
# WiLoR (hands_wilor.h5) – restructures per-detection to per-frame
# ---------------------------------------------------------------------------


def load_wilor_for_fitting(
    h5_path: str | Path,
) -> dict:
    """Load WiLoR MANO H5 in the format expected by the optimizer.

    VLTK WiLoR H5 stores:
    - ``mano/betas``            (N_det, 10)
    - ``mano/global_orient``    (N_det, 1, 3, 3)
    - ``mano/hand_pose``        (N_det, 15, 3, 3)
    - ``right``                 (N_det,) boolean
    - ``img_idx``               (N_det, 2)  [start, count] per frame

    The optimizer expects per-frame dicts keyed by ``mano``.

    Returns:
        Container with ``.data`` dict compatible with ``h5_load_mano`` output.
    """
    from .utils_smplx import flipPoseRot

    with _open_for_fitting(h5_path) as hf:
        attrs = {k: v for k, v in hf.attrs.items()}
        num_frames = int(attrs["num_frames"])

        mano_betas = hf["mano"]["betas"][()]
        mano_global_orient = hf["mano"]["global_orient"][()]
        mano_hand_pose = hf["mano"]["hand_pose"][()]
        right_flags = hf["right"][()]

        if "img_idx" in hf:
            frame_idx = hf["img_idx"][()]
        elif "frame_idx" in hf:
            frame_idx = hf["frame_idx"][()]
        else:
            raise ValueError("WiLoR H5 missing 'img_idx' or 'frame_idx'")

    # Build per-frame arrays (same logic as original h5_load_mano)
    data_mano = {
        "betas_r": np.zeros((num_frames, 10), dtype=np.float32),
        "betas_l": np.zeros((num_frames, 10), dtype=np.float32),
        "global_orient_r": np.tile(np.eye(3, dtype=np.float32), (num_frames, 1, 1)),
        "global_orient_l": np.tile(np.eye(3, dtype=np.float32), (num_frames, 1, 1)),
        "right_hand_pose": np.tile(np.eye(3, dtype=np.float32)[None, None], (num_frames, 15, 1, 1)),
        "left_hand_pose": np.tile(np.eye(3, dtype=np.float32)[None, None], (num_frames, 15, 1, 1)),
        "success_r": np.zeros(num_frames, dtype=bool),
        "success_l": np.zeros(num_frames, dtype=bool),
    }

    # Handle both formats:
    #   - Flat per-detection: img_idx shape (N_det,) — each value is the frame
    #   - CSR-style: img_idx shape (num_frames, 2) — each row is [start, count]
    if frame_idx.ndim == 1:
        # Flat per-detection format: group detections by frame
        for det_i in range(len(frame_idx)):
            fi = int(frame_idx[det_i])
            is_right = bool(right_flags[det_i])
            side = "r" if is_right else "l"
            data_mano[f"success_{side}"][fi] = True
            data_mano[f"betas_{side}"][fi] = mano_betas[det_i]
            data_mano[f"global_orient_{side}"][fi] = mano_global_orient[det_i]
            pose_key = "right_hand_pose" if is_right else "left_hand_pose"
            data_mano[pose_key][fi] = mano_hand_pose[det_i]
    else:
        assert len(frame_idx) == num_frames
        for fi, (start, count) in enumerate(frame_idx):
            if count == 0:
                continue

            if count == 1:
                is_right = right_flags[start]
                side = "r" if is_right else "l"
                data_mano[f"success_{side}"][fi] = True
                data_mano[f"betas_{side}"][fi] = mano_betas[start]
                data_mano[f"global_orient_{side}"][fi] = mano_global_orient[start]
                pose_key = "right_hand_pose" if is_right else "left_hand_pose"
                data_mano[pose_key][fi] = mano_hand_pose[start]

            else:
                assert count == 2, f"Expected count 1 or 2, got {count}"
                data_mano["success_r"][fi] = True
                data_mano["success_l"][fi] = True

                is_right_pair = right_flags[start : start + 2]
                if is_right_pair[0]:
                    assert not is_right_pair[1]
                    ri, li = start, start + 1
                else:
                    assert is_right_pair[1]
                    ri, li = start + 1, start

                data_mano["betas_r"][fi] = mano_betas[ri]
                data_mano["betas_l"][fi] = mano_betas[li]
                data_mano["global_orient_r"][fi] = mano_global_orient[ri]
                data_mano["global_orient_l"][fi] = mano_global_orient[li]
                data_mano["right_hand_pose"][fi] = mano_hand_pose[ri]
                data_mano["left_hand_pose"][fi] = mano_hand_pose[li]

    # Fill failed-detection frames from the nearest successful frame instead of
    # leaving them at the identity rotation they were initialised to. An identity
    # global orientation points a signing hand in a canonical direction unrelated
    # to the true pose, so it reprojects hundreds of pixels away and dominates the
    # hand reprojection loss (mean hand2d ~2.5x higher). The reference pipeline
    # interpolates these interior gaps; nearest-neighbour fill is a close, robust
    # approximation (gaps are typically 1-3 frames). Leading/trailing runs are
    # additionally replaced by the NLF wrist in remapIndependentHandToBody via the
    # success masks, so only the copy-vs-interpolate difference remains here.
    def _nearest_fill(arr: np.ndarray, success: np.ndarray) -> np.ndarray:
        good = np.nonzero(success)[0]
        if len(good) == 0 or len(good) == len(success):
            return arr
        filled = arr.copy()
        bad = np.nonzero(~success)[0]
        # nearest good index for each bad frame (searchsorted on sorted `good`)
        pos = np.searchsorted(good, bad)
        left = good[np.clip(pos - 1, 0, len(good) - 1)]
        right = good[np.clip(pos, 0, len(good) - 1)]
        nearest = np.where(np.abs(bad - left) <= np.abs(right - bad), left, right)
        filled[bad] = arr[nearest]
        return filled

    for side in ("r", "l"):
        succ = data_mano[f"success_{side}"]
        data_mano[f"global_orient_{side}"] = _nearest_fill(data_mano[f"global_orient_{side}"], succ)
        data_mano[f"betas_{side}"] = _nearest_fill(data_mano[f"betas_{side}"], succ)
    data_mano["right_hand_pose"] = _nearest_fill(data_mano["right_hand_pose"], data_mano["success_r"])
    data_mano["left_hand_pose"] = _nearest_fill(data_mano["left_hand_pose"], data_mano["success_l"])

    # Flip left-hand rotations (mirror symmetry)
    for key in ("global_orient_l", "left_hand_pose"):
        data_mano[key] = flipPoseRot(torch.from_numpy(data_mano[key]).float())

    # Convert remaining arrays to tensors
    for key in list(data_mano.keys()):
        if key.startswith("success"):
            continue
        v = data_mano[key]
        if not torch.is_tensor(v):
            data_mano[key] = torch.from_numpy(v).float()

    class _Container:
        pass

    result = _Container()
    result.data = {
        "mano": data_mano,
        "_attrs": attrs,
        "frame_idx": frame_idx,
    }
    result.meta = attrs
    result.num_frames = num_frames
    return result


# ---------------------------------------------------------------------------
# RTMPose (wholebody_rtmpose.h5) – filtered mode
# ---------------------------------------------------------------------------


def load_rtm_for_fitting(
    h5_path: str | Path,
    zero_weights_out_frame: bool = True,
) -> dict:
    """Load RTMPose H5 in the format expected by the optimizer.

    VLTK RTMPose in filtered mode stores ``keypoints`` of shape
    ``(T, 1, 133, 3)`` where the last dimension is ``(x, y, confidence)``.
    The optimizer expects a ``people`` dict with ``person_0`` sub-dict.

    Returns:
        Dict compatible with ``readRTMDetections`` output.
    """
    with _open_for_fitting(h5_path) as hf:
        attrs = {k: v for k, v in hf.attrs.items()}
        resolution = attrs["resolution"]  # (H, W)
        is_filtered = bool(attrs.get("filter", True))
        video_path = str(attrs.get("video_path", ""))

        if is_filtered:
            kp = hf["keypoints"][()]  # (T, 1, 133, 3)
            # Squeeze person dimension → (T, 133, 3)
            if kp.ndim == 4 and kp.shape[1] == 1:
                kp = kp[:, 0]

            bboxes = hf["bboxes"][()] if "bboxes" in hf else None

            num_frames = kp.shape[0]
            output: dict = {
                "filter": False,
                "resolution": np.asarray(resolution),
                "video_path": video_path,
                "people": {
                    "person_0": {
                        "video_path": video_path,
                        "filter": False,
                        "keypoints": kp,
                        "bboxes": bboxes,
                        "successful_frames": np.arange(num_frames, dtype=np.int32),
                    },
                },
            }
        else:
            output = {
                "filter": False,
                "resolution": np.asarray(resolution),
                "video_path": video_path,
                "people": {},
            }
            for person_id in hf.keys():
                grp = hf[person_id]
                if not isinstance(grp, h5py.Group):
                    continue
                output["people"][person_id] = {
                    "video_path": video_path,
                    "filter": False,
                    "keypoints": grp["keypoints"][()],
                    "bboxes": grp["bboxes"][()],
                    "successful_frames": grp["successful_frames"][()],
                }

    if zero_weights_out_frame:
        h, w = int(resolution[0]), int(resolution[1])
        for pid in output["people"]:
            kp = output["people"][pid]["keypoints"]
            mask_oob = (kp[..., 0] < 0) | (kp[..., 0] >= w) | (kp[..., 1] < 0) | (kp[..., 1] >= h)
            kp[mask_oob, 2] = 0.0

    return output


# ---------------------------------------------------------------------------
# Depth (depth.h5)
# ---------------------------------------------------------------------------


def load_depth_for_fitting(
    h5_path: str | Path,
) -> dict:
    """Load depth H5 written by the depth extractor.

    Returns:
        Dict keyed by person_id, each with ``depths`` and ``depths_mask`` tensors.
    """
    output: dict = {}
    with _open_for_fitting(h5_path) as hf:
        output["attrs"] = dict(hf.attrs)
        for person_id in hf.keys():
            grp = hf[person_id]
            if not isinstance(grp, h5py.Group):
                continue
            output[person_id] = {
                "depths": torch.from_numpy(grp["depths"][()]).float(),
                "depths_mask": torch.from_numpy(grp["depths_mask"][()]).float(),
            }
    return output
