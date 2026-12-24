"""Canonical dense detection schema (``schema_version = 2``).

Every extractor writes this single layout via :func:`save_detections`, and
:func:`load_detections` reads it — *or* any of the older per-extractor layouts —
into a :class:`DetectionSequence`. The goal is one consistent, easy-to-use
shape across MediaPipe / WiLoR / NLF / TEASER / RTMPose.

The dense layout
----------------
Every array's first two axes are ``(num_frames, num_detections)`` — frame first,
then the detection slot. ``num_detections`` (``D``) is a single fixed value for
the whole file: the **maximum** number of detections in any frame (2 for hands,
1 for a single body/face). Frames with fewer detections leave their trailing
slots zero-filled, and the boolean ``valid`` mask says which slots are real::

    keypoints_2d  (T, D, K, 2)  float32   optional
    keypoints_3d  (T, D, K, 3)  float32   optional
    boxes         (T, D, 4)     float32   xyxy, optional
    box_scores    (T, D)        float32   per-detection confidence, optional
    valid         (T, D)        bool      real (True) vs zero-padded (False)
    handedness    (T, D)        int8      0=left, 1=right, -1=n/a   (hand models)
    person_id     (T, D)        int32     track / person id         (body models, optional)
    params/<name> (T, D, ...)   float32   model params (mano/smplx/flame fields), optional

H5 attrs: ``schema_version``, ``extractor``, ``fps``, ``num_frames``,
``num_detections``, ``keypoint_format`` (e.g. ``"mano_21"``, ``"smplx_55"``,
``"flame"``, ``"coco_wholebody_133"``, ``"mediapipe_holistic_75"``), and
optionally ``resolution`` and ``box_format`` (always ``"xyxy"``, written with
``boxes``; NLF files without it predate the fix and are read as xywh).

Usage
-----
    det = load_detections("video_wilor.h5")   # same call for ANY extractor
    det.num_frames, det.num_detections
    det[t]                # -> list[Detection] for frame t (only the real ones)
    det[t][0].keypoints_3d, det[t][0].box, det[t][0].handedness
    det.keypoints_3d      # raw dense (T, D, K, 3) array
    det.to_pose_sequence()  # flatten to a legacy (T, D*K, C) PoseSequence
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # registers Blosc/LZ4/ZStd/etc. filter plugins for h5py  # noqa: F401
import numpy as np

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2

# Per-detection 2-D arrays (T, D); everything else is keypoints/boxes/params.
_PER_DETECTION_SCALARS = ("box_scores", "handedness", "person_id")


def _compression_kwargs(compress: bool) -> dict:
    """LZ4 via hdf5plugin when available, else gzip — mirrors vlt.io.h5."""
    if not compress:
        return {}
    try:
        import hdf5plugin

        lz4 = hdf5plugin.LZ4()
        if hasattr(lz4, "filter_id"):
            opts = lz4.filter_options
            if isinstance(opts, dict):
                return {
                    "compression": lz4.filter_id,
                    "compression_opts": tuple(opts.values()) if opts else None,
                }
            if opts is None or isinstance(opts, (tuple, int)):
                return {"compression": lz4.filter_id, "compression_opts": opts}
    except (ImportError, AttributeError, TypeError) as e:  # pragma: no cover - env dependent
        logger.debug("hdf5plugin unavailable (%s); using gzip", e)
    return {"compression": "gzip", "compression_opts": 4}


# Top-level legacy keys with dedicated canonical homes (everything else that is a
# per-detection array gets swept into params/ so the conversion is lossless).
_LEGACY_HANDLED = frozenset(
    {
        "img_idx",
        "frame_idx",
        "kpts_2d",
        "kpts_3d",
        "joints2d",
        "joints3d",
        "bboxes",
        "boxes",
        "confidence",
        "boxes_scores",
        "right",
        "joint_uncertainties",
        "poses",
        "successful_frames",
        "num_detections",
        "num_frames",
    }
)
_LEGACY_GROUPS = ("mano", "smplx", "flame")


def _is_leaf(obj) -> bool:
    """True for an array-like dataset, False for a group/mapping."""
    return isinstance(obj, (np.ndarray, h5py.Dataset))


class _MappingH5:
    """Adapts an in-memory ``{key: ndarray | nested-dict}`` results dict to the
    small subset of the ``h5py.File`` API that :func:`_load_legacy` uses, so the
    *same* densification builds the canonical schema from a writer's results."""

    def __init__(self, data: dict, attrs: dict | None = None):
        self._d = data
        self.attrs = attrs or {}

    def __contains__(self, key):
        if key in self._d:
            return True
        if "/" in key:  # h5py-style nested path, e.g. "mano/global_orient"
            head, rest = key.split("/", 1)
            return isinstance(self._d.get(head), dict) and rest in self[head]
        return False

    def __getitem__(self, key):
        if key in self._d:
            v = self._d[key]
            return _MappingH5(v) if isinstance(v, dict) else np.asarray(v)
        if "/" in key:
            head, rest = key.split("/", 1)
            return self[head][rest]
        raise KeyError(key)

    def keys(self):
        return self._d.keys()

    def __iter__(self):
        return iter(self._d)


def detection_to_legacy_flat(det) -> tuple[dict, dict]:
    """Flatten a :class:`DetectionSequence` back to the flat per-detection legacy
    view (``img_idx`` + flat arrays + nested model groups) that older H5-reading
    code expects. Used by :func:`open_legacy_h5` to serve canonical files to
    legacy consumers unchanged."""
    order = [
        (t, d) for t in range(det.num_frames) for d in range(det.num_detections) if det.valid[t, d]
    ]
    img_idx = np.array([t for (t, _) in order], dtype=np.int32)

    def flat(arr):
        if arr is None:
            return None
        if not order:
            return np.empty((0, *arr.shape[2:]), dtype=arr.dtype)
        return np.stack([arr[t, d] for (t, d) in order])

    out: dict = {"img_idx": img_idx, "successful_frames": img_idx}
    if det.keypoints_3d is not None:
        out["joints3d"] = out["kpts_3d"] = flat(det.keypoints_3d)
    if det.keypoints_2d is not None:
        out["joints2d"] = out["kpts_2d"] = flat(det.keypoints_2d)
    if det.boxes is not None:
        out["boxes"] = out["bboxes"] = flat(det.boxes)  # both legacy box-key names
    if det.box_scores is not None:
        out["boxes_scores"] = flat(det.box_scores)
    if det.handedness is not None and order:
        out["right"] = np.array([det.handedness[t, d] == 1 for (t, d) in order], dtype=bool)
    if det.person_id is not None and order:
        out["person_id"] = np.array([det.person_id[t, d] for (t, d) in order], dtype=np.int32)
    if det.keypoint_scores is not None:
        ks = np.clip(det.keypoint_scores, 1e-6, 1.0)
        out["joint_uncertainties"] = flat(1.0 / ks - 1.0)  # NLF: recover u from 1/(1+u)
    for key, arr in det.params.items():
        farr = flat(arr)
        if "/" in key:
            grp, field = key.split("/", 1)
            out.setdefault(grp, {})[field] = farr
        else:
            out[key] = farr
    attrs = {**det.attrs, "num_frames": det.num_frames, "fps": det.fps, "extractor": det.extractor}
    return out, attrs


@contextmanager
def open_legacy_h5(path):
    """Context manager yielding an h5py-like handle for legacy *or* canonical files.

    Legacy files are opened directly with h5py; canonical (``schema_version >= 2``)
    files are served through an in-memory flat view (:class:`_MappingH5`) that
    mimics the old per-detection layout, so legacy H5-reading code keeps working
    without modification.
    """
    with h5py.File(str(path), "r") as hf:
        canonical = float(hf.attrs.get("schema_version", 0)) >= 2
    if not canonical:
        with h5py.File(str(path), "r") as hf:
            yield hf
        return
    flat, attrs = detection_to_legacy_flat(load_detections(path))
    yield _MappingH5(flat, attrs)


def select_teaser_group(hf, person: str | int = "largest"):
    """Resolve which group inside a TEASER handle holds the FLAME params.

    TEASER writes two layouts. The flat single-person layout keeps ``cam`` /
    ``pose_params`` / ``successful_frames`` / ``flame`` at the top level (this
    is also what the canonical schema exposes through :func:`open_legacy_h5`).
    Run with ``save_all_bbox=True``, TEASER instead nests one such group per
    detected person under integer-named top-level keys (``"0"``, ``"1"`` ...),
    so there is no top-level ``cam`` and flat readers can't find it.

    Args:
        hf: An open h5py-like handle (raw file, group, or flat view).
        person: ``"largest"``/``"auto"`` for the longest track (the signer), or
            an ``int`` index into the tracks ranked largest-first.

    Returns:
        The handle itself for the flat layout, or the chosen person sub-group.
        Falls back to the handle unchanged if no usable person groups are found
        (so callers still raise their own familiar "missing dataset" errors).
    """
    if "cam" in hf or "successful_frames" in hf or "frame_idx" in hf:
        return hf  # flat single-person / canonical layout

    groups: list[tuple[int, str, Any]] = []
    for key in hf.keys():
        grp = hf[key]
        if not isinstance(grp, h5py.Group):
            continue
        if "cam" in grp and "flame" in grp and "successful_frames" in grp:
            n = int(np.asarray(grp["successful_frames"]).shape[0])
            groups.append((n, str(key), grp))
    if not groups:
        return hf

    groups.sort(key=lambda t: t[0], reverse=True)  # largest track first
    if isinstance(person, bool):  # guard: bool is an int subclass
        raise ValueError(f"Unsupported TEASER person selector: {person!r}")
    if isinstance(person, str):
        if person not in ("largest", "auto"):
            raise ValueError(f"Unsupported TEASER person selector: {person!r}")
        idx = 0
    elif isinstance(person, (int, np.integer)):
        idx = int(person)
        if idx < 0 or idx >= len(groups):
            logger.warning(
                "TEASER person index %d out of range (%d tracked); using largest.",
                idx,
                len(groups),
            )
            idx = 0
    else:
        raise ValueError(f"Unsupported TEASER person selector: {person!r}")

    n, name, grp = groups[idx]
    logger.info(
        "TEASER multi-person file: %d person groups; using person %r (%d frames).",
        len(groups),
        name,
        n,
    )
    return grp


# ---------------------------------------------------------------------------
# In-memory views
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """One detection (a hand, a person, a face) within a single frame."""

    frame: int
    slot: int
    box: np.ndarray | None = None  # (4,) xyxy
    box_score: float | None = None
    keypoints_2d: np.ndarray | None = None  # (K, 2)
    keypoints_3d: np.ndarray | None = None  # (K, 3)
    keypoint_scores: np.ndarray | None = None  # (K,) per-keypoint confidence
    handedness: int | None = None  # 0=left, 1=right, -1/None=n/a
    person_id: int | None = None
    params: dict[str, np.ndarray] = field(default_factory=dict)  # model params for this detection


class DetectionSequence:
    """Dense ``(num_frames, num_detections, ...)`` detection container.

    Index it by frame: ``seq[t]`` returns the list of real :class:`Detection`
    objects in frame ``t`` (padded/invalid slots are skipped).
    """

    def __init__(
        self,
        *,
        num_frames: int,
        num_detections: int,
        valid: np.ndarray,
        fps: float,
        extractor: str,
        keypoint_format: str | None = None,
        keypoints_2d: np.ndarray | None = None,
        keypoints_3d: np.ndarray | None = None,
        keypoint_scores: np.ndarray | None = None,
        boxes: np.ndarray | None = None,
        box_scores: np.ndarray | None = None,
        handedness: np.ndarray | None = None,
        person_id: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
        attrs: dict[str, Any] | None = None,
    ):
        self.num_frames = int(num_frames)
        self.num_detections = int(num_detections)
        self.valid = valid.astype(bool)
        self.fps = float(fps)
        self.extractor = extractor
        self.keypoint_format = keypoint_format
        self.keypoints_2d = keypoints_2d
        self.keypoints_3d = keypoints_3d
        self.keypoint_scores = keypoint_scores
        self.boxes = boxes
        self.box_scores = box_scores
        self.handedness = handedness
        self.person_id = person_id
        self.params = params or {}
        self.attrs = attrs or {}

    # -- shape helpers ------------------------------------------------------
    @property
    def counts(self) -> np.ndarray:
        """``(T,)`` number of real detections per frame."""
        return self.valid.sum(axis=1).astype(int)

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, frame: int) -> list[Detection]:
        if frame < 0:
            frame += self.num_frames
        dets: list[Detection] = []
        for d in range(self.num_detections):
            if not self.valid[frame, d]:
                continue
            dets.append(
                Detection(
                    frame=frame,
                    slot=d,
                    box=None if self.boxes is None else self.boxes[frame, d],
                    box_score=None if self.box_scores is None else float(self.box_scores[frame, d]),
                    keypoints_2d=None if self.keypoints_2d is None else self.keypoints_2d[frame, d],
                    keypoints_3d=None if self.keypoints_3d is None else self.keypoints_3d[frame, d],
                    keypoint_scores=(
                        None if self.keypoint_scores is None else self.keypoint_scores[frame, d]
                    ),
                    handedness=None if self.handedness is None else int(self.handedness[frame, d]),
                    person_id=None if self.person_id is None else int(self.person_id[frame, d]),
                    params={k: v[frame, d] for k, v in self.params.items()},
                )
            )
        return dets

    @classmethod
    def from_extractor_results(cls, results: dict, attrs: dict) -> DetectionSequence:
        """Build a canonical DetectionSequence from an extractor's in-memory
        results dict (legacy-keyed flat arrays + nested model-param groups),
        reusing the same densification as the legacy file reader."""
        return _load_legacy(_MappingH5(results, attrs), None)

    def save(
        self,
        path: str | Path,
        compress: bool = True,
        extra_attrs: dict[str, Any] | None = None,
    ) -> Path:
        """Write this sequence to the canonical dense schema H5."""
        return save_detections(
            path,
            valid=self.valid,
            fps=self.fps,
            extractor=self.extractor,
            keypoint_format=self.keypoint_format,
            keypoints_2d=self.keypoints_2d,
            keypoints_3d=self.keypoints_3d,
            keypoint_scores=self.keypoint_scores,
            boxes=self.boxes,
            box_scores=self.box_scores,
            handedness=self.handedness,
            person_id=self.person_id,
            params=self.params or None,
            resolution=self.attrs.get("resolution"),
            extra_attrs=extra_attrs,
            compress=compress,
        )

    def to_pose_sequence(self, which: str = "keypoints_3d"):
        """Flatten the detection axis into the keypoint axis -> legacy PoseSequence.

        ``(T, D, K, C)`` becomes ``(T, D*K, C)`` (e.g. WiLoR both-hands -> ``(T, 42, 3)``),
        so existing ``(T, N, C)`` consumers keep working.
        """
        from vlt.data.core import PoseSequence

        arr = getattr(self, which)
        if arr is None:
            raise ValueError(f"{which} not present in this DetectionSequence")
        T, D, K, C = arr.shape
        data = arr.reshape(T, D * K, C).astype(np.float32)
        return PoseSequence(
            data=data,
            fps=self.fps,
            format=self.extractor,
            metadata={"num_detections": D, "keypoint_format": self.keypoint_format},
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"DetectionSequence(extractor={self.extractor!r}, frames={self.num_frames}, "
            f"detections={self.num_detections}, kpt_format={self.keypoint_format!r})"
        )


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def save_detections(
    path: str | Path,
    *,
    valid: np.ndarray,
    fps: float,
    extractor: str,
    keypoint_format: str | None = None,
    keypoints_2d: np.ndarray | None = None,
    keypoints_3d: np.ndarray | None = None,
    keypoint_scores: np.ndarray | None = None,
    boxes: np.ndarray | None = None,
    box_scores: np.ndarray | None = None,
    handedness: np.ndarray | None = None,
    person_id: np.ndarray | None = None,
    params: dict[str, np.ndarray] | None = None,
    resolution: tuple[int, int] | None = None,
    extra_attrs: dict[str, Any] | None = None,
    compress: bool = True,
) -> Path:
    """Write the canonical dense detection schema to ``path``.

    ``valid`` ``(T, D)`` is required and defines the shape; every other array
    must share its first two axes ``(T, D)``. Returns the written path.
    """
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2:
        raise ValueError(f"valid must be (num_frames, num_detections), got {valid.shape}")
    T, D = valid.shape
    ck = _compression_kwargs(compress)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _check(name, arr, ndim):
        arr = np.asarray(arr)
        if arr.shape[0] != T or arr.shape[1] != D:
            raise ValueError(f"{name} first two axes must be ({T}, {D}), got {arr.shape}")
        if arr.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-D, got {arr.ndim}-D {arr.shape}")
        return arr

    with h5py.File(path, "w") as f:
        f.create_dataset("valid", data=valid, **ck)
        if keypoints_2d is not None:
            f.create_dataset(
                "keypoints_2d",
                data=_check("keypoints_2d", keypoints_2d, 4).astype(np.float32),
                **ck,
            )
        if keypoints_3d is not None:
            f.create_dataset(
                "keypoints_3d",
                data=_check("keypoints_3d", keypoints_3d, 4).astype(np.float32),
                **ck,
            )
        if keypoint_scores is not None:
            f.create_dataset(
                "keypoint_scores",
                data=_check("keypoint_scores", keypoint_scores, 3).astype(np.float32),
                **ck,
            )
        if boxes is not None:
            f.create_dataset("boxes", data=_check("boxes", boxes, 3).astype(np.float32), **ck)
            # Marks the file as written with xyxy boxes; see _fix_nlf_xywh_boxes.
            f.attrs["box_format"] = "xyxy"
        if box_scores is not None:
            f.create_dataset(
                "box_scores", data=_check("box_scores", box_scores, 2).astype(np.float32), **ck
            )
        if handedness is not None:
            f.create_dataset(
                "handedness", data=_check("handedness", handedness, 2).astype(np.int8), **ck
            )
        if person_id is not None:
            f.create_dataset(
                "person_id", data=_check("person_id", person_id, 2).astype(np.int32), **ck
            )
        if params:
            g = f.create_group("params")
            for name, arr in params.items():
                arr = np.asarray(arr)
                if arr.shape[0] != T or arr.shape[1] != D:
                    raise ValueError(
                        f"params/{name} first two axes must be ({T}, {D}), got {arr.shape}"
                    )
                g.create_dataset(name, data=arr.astype(np.float32), **ck)

        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["extractor"] = extractor
        f.attrs["fps"] = float(fps)
        f.attrs["num_frames"] = T
        f.attrs["num_detections"] = D
        if keypoint_format:
            f.attrs["keypoint_format"] = keypoint_format
        if resolution is not None:
            f.attrs["resolution"] = list(resolution)
        for k, v in (extra_attrs or {}).items():
            f.attrs[k] = v if isinstance(v, (str, int, float, bool)) else json.dumps(v)
    return path


# ---------------------------------------------------------------------------
# Reader (canonical v2 + legacy adapters)
# ---------------------------------------------------------------------------


def load_detections(path: str | Path) -> DetectionSequence:
    """Read a detection H5 into a :class:`DetectionSequence`.

    Handles the canonical dense schema (``schema_version >= 2``) directly, and
    falls back to the legacy per-extractor layouts (WiLoR/NLF ``img_idx``,
    TEASER/MediaPipe ``frame_idx``) so existing files keep working.
    """
    try:
        import hdf5plugin  # noqa: F401 — registers the LZ4 filter for compressed files
    except ImportError:
        # hdf5plugin is optional: it is only needed to *decode* LZ4-compressed
        # datasets. h5py reads gzip/uncompressed files (the writer's fallback when
        # hdf5plugin is absent) without it, so core reads must not hard-depend on it.
        pass

    path = Path(path)
    with h5py.File(path, "r") as f:
        if float(f.attrs.get("schema_version", 0)) >= 2:
            det = _load_v2(f)
        else:
            det = _load_legacy(f, path)
        _fix_nlf_xywh_boxes(det, f.attrs.get("box_format"))
        return det


def _fix_nlf_xywh_boxes(det: DetectionSequence, box_format: Any) -> None:
    """Convert boxes in NLF files written before the xyxy fix from xywh to xyxy.

    Older NLF extraction stored the detector's ``[x, y, w, h]`` boxes as they
    were, although the schema says xyxy. Files written since carry a
    ``box_format`` attribute, so an NLF file without one has xywh boxes.
    """
    if det.extractor != "nlf" or det.boxes is None or box_format is not None:
        return
    boxes = det.boxes.astype(np.float32, copy=True)
    boxes[..., 2:4] += boxes[..., 0:2]
    det.boxes = boxes
    logger.debug("Converted xywh boxes in an older NLF file to xyxy")


def _load_v2(f: h5py.File) -> DetectionSequence:
    params: dict[str, np.ndarray] = {}
    if "params" in f:
        # Param names may contain "/" (e.g. "mano/betas"), which h5py stores as
        # nested subgroups — walk recursively to recover the leaf datasets.
        f["params"].visititems(
            lambda name, obj: (
                params.__setitem__(name, obj[:]) if isinstance(obj, h5py.Dataset) else None
            )
        )

    def get(name):
        return f[name][:] if name in f else None

    attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
    return DetectionSequence(
        num_frames=int(f.attrs["num_frames"]),
        num_detections=int(f.attrs["num_detections"]),
        valid=f["valid"][:],
        fps=float(f.attrs["fps"]),
        extractor=str(f.attrs.get("extractor", "unknown")),
        keypoint_format=f.attrs.get("keypoint_format"),
        keypoints_2d=get("keypoints_2d"),
        keypoints_3d=get("keypoints_3d"),
        keypoint_scores=get("keypoint_scores"),
        boxes=get("boxes"),
        box_scores=get("box_scores"),
        handedness=get("handedness"),
        person_id=get("person_id"),
        params=params,
        attrs=attrs,
    )


def _frame_groups(f: h5py.File, num_frames: int) -> tuple[list[np.ndarray], int]:
    """Return, for each frame, the row indices of its detections, + max count (D).

    Works for the legacy index schemes: ``img_idx (M,)`` / ``successful_frames (M,)``
    (frame number per row) and ``frame_idx (T,2)`` (``[start, count]`` per frame).
    """
    idx_key = (
        "img_idx" if "img_idx" in f else ("successful_frames" if "successful_frames" in f else None)
    )
    if idx_key is not None:
        img_idx = f[idx_key][:]
        groups = [np.where(img_idx == t)[0] for t in range(num_frames)]
    elif "frame_idx" in f:
        fi = f["frame_idx"][:]
        groups = [np.arange(s, s + c) for s, c in fi]
    else:
        # dense, one detection per frame (e.g. mediapipe poses with no sparse index)
        groups = [np.array([t]) for t in range(num_frames)]
    D = max((len(g) for g in groups), default=1) or 1
    return groups, D


def _scatter(
    rows: np.ndarray, groups: list[np.ndarray], T: int, D: int
) -> tuple[np.ndarray, np.ndarray]:
    """Place flat per-detection ``rows`` into a dense ``(T, D, ...)`` array + valid mask."""
    out = np.zeros((T, D, *rows.shape[1:]), dtype=np.float32)
    valid = np.zeros((T, D), dtype=bool)
    for t, idxs in enumerate(groups):
        for slot, r in enumerate(idxs[:D]):
            out[t, slot] = rows[r]
            valid[t, slot] = True
    return out, valid


def _load_legacy(f: h5py.File, path: Path | None = None) -> DetectionSequence:
    # Multi-person TEASER (save_all_bbox=True) nests one FLAME track per detected
    # person under integer keys, so successful_frames/flame live inside a subgroup
    # rather than at the top level. Resolve the signer (largest track) up front so
    # the flat reader below sees them; a no-op for every other legacy layout.
    root = f
    f = select_teaser_group(f)
    extractor = str(root.attrs.get("extractor", root.attrs.get("format", "unknown")))
    if extractor == "unknown" and f is not root:
        extractor = "teaser"  # resolved into a per-person TEASER group
    num_frames = int(root.attrs.get("num_frames", 0)) or _infer_num_frames(f)
    groups, D = _frame_groups(f, num_frames)
    res = root.attrs.get("resolution")
    common: dict[str, Any] = dict(
        num_frames=num_frames,
        num_detections=D,
        fps=float(root.attrs.get("fps", 25.0)),
        extractor=extractor,
        attrs={"legacy": True, "resolution": res.tolist() if hasattr(res, "tolist") else res},
    )

    # ---- RTMPose: filtered dense (T, N, 133, 3) "keypoints" ---------------
    if extractor == "rtmpose" and "keypoints" in f and f["keypoints"].ndim == 4:
        kp_raw = f["keypoints"][:].astype(np.float32)  # (T, N, 133, 3)
        T, N, K, C = kp_raw.shape
        kp2d = kp_raw[:, :, :, :2]  # (T, N, 133, 2)
        kp_scores = kp_raw[:, :, :, 2] if C >= 3 else None  # (T, N, 133)
        # valid = any keypoint in the person slot is non-NaN
        valid_rtm = ~np.all(np.isnan(kp2d), axis=(2, 3))  # (T, N)
        boxes_rtm = None
        if "bboxes" in f:
            bx = f["bboxes"][:].astype(np.float32)  # (T, N, 2, 3) TL/BR xy+score
            boxes_rtm = np.concatenate(
                [bx[:, :, 0, :2], bx[:, :, 1, :2]], axis=-1  # (T, N, 4) xyxy
            )
        # keypoints_3d mirrors the raw (x, y, conf) layout so callers that read
        # keypoints_3d[:, :, 2] as confidence (the documented convention) work correctly.
        kp3d = (
            kp_raw
            if C >= 3
            else np.concatenate([kp2d, np.zeros((*kp2d.shape[:3], 1), dtype=np.float32)], axis=-1)
        )
        return DetectionSequence(
            num_frames=T,
            num_detections=N,
            valid=valid_rtm,
            fps=float(f.attrs.get("fps", 25.0)),
            extractor="rtmpose",
            keypoint_format="coco_wholebody_133",
            keypoints_2d=np.nan_to_num(kp2d, nan=0.0),
            keypoints_3d=np.nan_to_num(kp3d, nan=0.0),
            keypoint_scores=np.nan_to_num(kp_scores, nan=0.0) if kp_scores is not None else None,
            boxes=boxes_rtm,
            attrs=dict(common["attrs"]),
        )

    # ---- MediaPipe: dense (T, 75, 3) "poses" + confidence -----------------
    if "poses" in f and "mano" not in f and "smplx" not in f:
        poses = f["poses"][:]  # (T, K, C)
        T, K, C = poses.shape
        kp = poses[:, None, :, :]  # -> (T, 1, K, C)
        mp_valid = np.ones((T, 1), dtype=bool)
        ks = None
        if "confidence" in f and f["confidence"].ndim == 2:  # (T, K) per-keypoint
            ks = f["confidence"][:][:, None, :].astype(np.float32)
        return DetectionSequence(
            num_frames=T,
            num_detections=1,
            valid=mp_valid,
            fps=float(f.attrs.get("fps", 25.0)),
            extractor="mediapipe",
            keypoint_format="mediapipe_holistic_75",
            keypoints_3d=kp.astype(np.float32),
            keypoint_scores=ks,
            attrs=dict(common["attrs"]),
        )

    kp3 = _key(f, "kpts_3d", "joints3d")
    kp2 = _key(f, "kpts_2d", "joints2d")
    box = _key(f, "bboxes", "boxes")

    keypoints_3d: np.ndarray | None = None
    keypoints_2d: np.ndarray | None = None
    boxes: np.ndarray | None = None
    box_scores: np.ndarray | None = None
    handedness: np.ndarray | None = None
    valid: np.ndarray | None = None
    if kp3 is not None:
        keypoints_3d, valid = _scatter(f[kp3][:], groups, num_frames, D)
    if kp2 is not None:
        keypoints_2d, v2 = _scatter(f[kp2][:], groups, num_frames, D)
        if valid is None:
            valid = v2
    if box is not None:
        b = np.asarray(f[box][:])
        if b.ndim == 3 and b.shape[1:] == (2, 2):  # corner format (M, 2, 2) -> xyxy
            b = b.reshape(b.shape[0], 4)
        if b.ndim == 2 and b.shape[1] == 5:  # nlf: xyxy + score
            box_scores, _ = _scatter(b[:, 4], groups, num_frames, D)
            b = b[:, :4]
        boxes, valid_b = _scatter(b, groups, num_frames, D)
        if valid is None:
            valid = valid_b
    if "confidence" in f and f["confidence"].ndim == 1:
        box_scores, _ = _scatter(f["confidence"][:], groups, num_frames, D)
    if "boxes_scores" in f:
        box_scores, _ = _scatter(f["boxes_scores"][:], groups, num_frames, D)
    if "right" in f:
        h = f["right"][:].astype(np.int8)  # True=right -> 1, False=left -> 0
        handedness, _ = _scatter(h.astype(np.float32), groups, num_frames, D)
        handedness = handedness.astype(np.int8)

    # model params: namespaced group (mano/ smplx/ flame/) -> params/<group>_<field>
    params = {}
    kpt_fmt = None
    for grp in ("mano", "smplx", "flame"):
        if grp in f:
            kpt_fmt = {"mano": "mano_21", "smplx": "smplx_55", "flame": "flame"}[grp]
            for field_name in f[grp]:
                arr, _ = _scatter(f[grp][field_name][:], groups, num_frames, D)
                params[f"{grp}/{field_name}"] = arr
    if kp3 is not None and kpt_fmt is None:
        kpt_fmt = f"keypoints_{f[kp3].shape[1]}"

    if valid is None:
        valid = np.zeros((num_frames, D), dtype=bool)
        for t, idxs in enumerate(groups):
            valid[t, : min(len(idxs), D)] = True

    # NLF stores per-joint uncertainty -> convert to a per-keypoint confidence.
    keypoint_scores = None
    if "joint_uncertainties" in f:
        u, _ = _scatter(f["joint_uncertainties"][:], groups, num_frames, D)
        keypoint_scores = (1.0 / (1.0 + u)).astype(np.float32)

    # Lossless sweep: any remaining top-level per-detection array (cam,
    # pose_params, ...) is preserved under params/ so nothing is dropped.
    # This must also fire when M == 0 (a file with no detections): the empty
    # (0, ...) arrays still scatter to dense (T, D, ...) params, keeping the
    # schema symmetric with the model groups above — otherwise cam/pose_params
    # silently vanish for no-detection files while flame/ survives, and legacy
    # consumers crash on the missing dataset.
    M = sum(len(g) for g in groups)
    for key in list(f.keys()):
        if key in _LEGACY_HANDLED or key in _LEGACY_GROUPS or key in params:
            continue
        obj = f[key]
        if not _is_leaf(obj):
            continue
        arr = np.asarray(obj)  # full read; never index a possibly-0-dim handle
        if arr.ndim >= 1 and arr.shape[0] == M:
            params[key], _ = _scatter(arr, groups, num_frames, D)

    return DetectionSequence(
        num_frames=num_frames,
        num_detections=D,
        valid=valid,
        fps=common["fps"],
        extractor=extractor,
        keypoint_format=kpt_fmt,
        keypoints_2d=keypoints_2d,
        keypoints_3d=keypoints_3d,
        keypoint_scores=keypoint_scores,
        boxes=boxes,
        box_scores=box_scores,
        handedness=handedness,
        params=params,
        attrs=dict(common["attrs"]),
    )


def _key(f: h5py.File, *names: str) -> str | None:
    for n in names:
        if n in f:
            return n
    return None


def _infer_num_frames(f: h5py.File) -> int:
    if "frame_idx" in f:
        return f["frame_idx"].shape[0]
    if "img_idx" in f:
        return int(f["img_idx"][:].max()) + 1
    if "successful_frames" in f:  # legacy TEASER: frame index per detection
        sf = f["successful_frames"][:]
        return int(sf.max()) + 1 if len(sf) else 0
    if "poses" in f:
        return f["poses"].shape[0]
    raise ValueError("cannot infer num_frames from H5")
