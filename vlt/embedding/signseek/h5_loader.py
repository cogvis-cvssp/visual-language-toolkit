# Adapted from SignSeek (https://github.com/sobhanasasi/SignSeek, commit e5b5151):
# the per-clip H5 layout read by datasets.py (read_compressed_kp_with_index).
"""Read RTMPose-133 pose clips from H5 files for SignSeek.

Two file layouts are recognised, by their contents:

* **VLT RTMPose** (``vlt extract rtmpose``, filtered mode): ``keypoints
  (T, N, 133, 3)`` = (x, y, confidence) with ``attrs["extractor"] == "rtmpose"``;
  NaN means the person slot is absent in that frame.
* **SignSeek**: ``keypoints (T, 133, 2)`` pixel x, y and ``keypoint_scores
  (T, 133)`` -- one person per frame.

Unfiltered VLT RTMPose files (``person_<i>/...`` groups) are rejected.

Coordinates must be pixels (or scaled equally in x and y): SignSeek's
normalisation is invariant to translation and uniform scale only. Extract with
``vlt extract rtmpose --kpt-thr 0.3``: SignSeek zeroes joints at confidence
<= 0.3, but VLT's default ``kpt_thr`` of 0.5 already discards the joints in
between.

Only numpy + h5py are needed (no torch).
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

from vlt.embedding.signseek.preprocessing import (
    CONF_THRESHOLD,
    NUM_KEYPOINTS,
    has_enough_body_points,
)

logger = logging.getLogger(__name__)

VLT_RTMPOSE = "vlt_rtmpose"
SIGNSEEK = "signseek"

# Real pixel coordinates of a confident skeleton are far above this; keypoints all
# at or below it are normalised to [0, 1].
_NORMALISED_MAX = 1.5


class PoseClips:
    """One pose H5 file, read from disk once.

    Reading happens when the object is created; :meth:`clip` then only slices
    in-memory arrays, so any number of clips (e.g. the segments of a video) can
    be taken without touching the file again.

    Attributes:
        path: The file.
        format: ``"vlt_rtmpose"`` or ``"signseek"``.
        num_frames: Frames in the file.
        num_persons: Person slots (1 for the SignSeek layout).
        fps: Frame rate, or ``None`` when the file does not record one.
        kpt_thr: ``kpt_thr`` the poses were extracted with, when recorded.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is not a supported pose layout, is unfiltered,
            lacks 133 keypoints, or has no frames.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Pose file not found: {self.path}")

        try:
            import hdf5plugin  # noqa: F401 -- registers the LZ4 filter of compressed VLT files
        except ImportError:
            pass  # optional: gzip / uncompressed files read without it

        resolution = None
        with h5py.File(self.path, "r") as f:
            attrs = dict(f.attrs)
            resolution = attrs.get("resolution")
            self.fps: float | None = float(attrs["fps"]) if "fps" in attrs else None
            self.kpt_thr: float | None = float(attrs["kpt_thr"]) if "kpt_thr" in attrs else None
            kind = self._detect(f, attrs)
            if kind == SIGNSEEK:
                kp = f["keypoints"][:]
                sc = f["keypoint_scores"][:]
                # SignSeek reads exactly attrs["num_frames"] rows; a writer may preallocate
                # or pad the datasets, and the padding must not be embedded.
                declared = np.asarray(attrs.get("num_frames", len(kp))).reshape(-1)
                n = int(declared[0]) if declared.size else len(kp)
                if 0 <= n <= len(kp):
                    kp, sc = kp[:n], sc[:n]
                self._xy, self._scores, self._valid = self._from_signseek(kp, sc)
            else:
                self._xy, self._scores, self._valid = self._from_vlt(f, attrs)
        self.format = kind

        self.num_frames = int(self._xy.shape[0])
        self.num_persons = int(self._xy.shape[1])
        if self.num_frames == 0:
            raise ValueError(f"{self.path}: pose file has no frames")
        self._rescale_if_normalised(resolution)

    # -- construction --------------------------------------------------------
    def _detect(self, f: h5py.File, attrs: dict) -> str:
        if any(k.startswith("person_") for k in f):
            raise ValueError(
                f"{self.path}: unfiltered RTMPose H5 (person_<i>/ groups) is not supported; "
                "re-extract with filtering enabled (the default for `vlt extract rtmpose`)"
            )
        if "keypoints" in f and "keypoint_scores" in f and f["keypoints"].ndim == 3:
            shape = f["keypoints"].shape
            if shape[1:] != (NUM_KEYPOINTS, 2):
                raise ValueError(
                    f"{self.path}: expected keypoints of shape (T, 133, 2), got {shape}; "
                    "SignSeek needs RTMPose COCO-WholeBody 133 keypoints"
                )
            return SIGNSEEK
        if str(attrs.get("extractor", "")) == "rtmpose" and "keypoints" in f:
            shape = f["keypoints"].shape
            if len(shape) != 4 or shape[2] != NUM_KEYPOINTS or shape[3] < 3:
                raise ValueError(
                    f"{self.path}: expected keypoints of shape (T, N, 133, 3), got {shape}; "
                    "SignSeek needs RTMPose COCO-WholeBody 133 keypoints with scores"
                )
            return VLT_RTMPOSE
        if (
            str(attrs.get("extractor", "")) == "rtmpose"
            and float(attrs.get("schema_version", 0)) >= 2
        ):
            # canonical schema (e.g. DetectionSequence.save / `vlt convert`), read by load_detections
            points = f["keypoints_2d"] if "keypoints_2d" in f else f.get("keypoints_3d")
            if points is None or points.ndim != 4 or points.shape[2] != NUM_KEYPOINTS:
                raise ValueError(
                    f"{self.path}: expected RTMPose keypoints of shape (T, N, 133, ...), "
                    "SignSeek needs RTMPose COCO-WholeBody 133 keypoints"
                )
            return VLT_RTMPOSE
        raise ValueError(
            f"{self.path}: not a recognised pose file. Expected an VLT RTMPose H5 "
            "(`vlt extract rtmpose`: keypoints (T, N, 133, 3)) or a SignSeek H5 "
            "(keypoints (T, 133, 2) + keypoint_scores (T, 133))"
        )

    def _from_signseek(self, kp: np.ndarray, sc: np.ndarray):
        if sc.shape != kp.shape[:2]:
            raise ValueError(
                f"{self.path}: keypoint_scores shape {sc.shape} does not match "
                f"keypoints {kp.shape}"
            )
        xy = np.nan_to_num(kp.astype(np.float32))[:, None]  # (T, 1, 133, 2)
        scores = np.nan_to_num(sc.astype(np.float32))[:, None]  # (T, 1, 133)
        return xy, scores, np.ones((kp.shape[0], 1), dtype=bool)

    def _from_vlt(self, f: h5py.File, attrs: dict):
        """Keypoints, scores and person validity from the open file, reading only
        those datasets (the layouts :func:`vlt.io.detections.load_detections` reads)."""
        if float(attrs.get("schema_version", 0)) >= 2:
            kp2 = f["keypoints_2d"][:] if "keypoints_2d" in f else None
            kp3 = f["keypoints_3d"][:] if "keypoints_3d" in f else None
            xy = kp2 if kp2 is not None else (kp3[..., :2] if kp3 is not None else None)
            scores = (
                f["keypoint_scores"][:]
                if "keypoint_scores" in f
                else (kp3[..., 2] if kp3 is not None else None)
            )
            if xy is None or scores is None:
                raise ValueError(f"{self.path}: no RTMPose keypoints and scores found")
            valid = np.asarray(f["valid"][:], dtype=bool)
        else:  # legacy filtered layout: keypoints (T, N, 133, 3) = (x, y, conf), NaN = absent
            raw = np.asarray(f["keypoints"][:], dtype=np.float32)
            xy, scores = raw[..., :2], raw[..., 2]
            valid = ~np.all(np.isnan(xy), axis=(2, 3))
        xy = np.nan_to_num(np.asarray(xy, dtype=np.float32), nan=0.0)
        scores = np.nan_to_num(np.asarray(scores, dtype=np.float32), nan=0.0)
        return xy, scores, valid

    def _rescale_if_normalised(self, resolution) -> None:
        confident = self._scores > CONF_THRESHOLD
        if not confident.any():
            return
        if float(np.abs(self._xy[confident]).max()) > _NORMALISED_MAX:
            return
        res = np.asarray(resolution).ravel() if resolution is not None else np.zeros(0)
        if res.size == 2 and (res > 0).all():  # (H, W), as VLT stores it
            h, w = float(res[0]), float(res[1])
            self._xy = self._xy * np.array([w, h], dtype=np.float32)
            logger.info(
                "%s: keypoints looked [0, 1]-normalised; scaled to pixels (%dx%d)", self.path, w, h
            )
        else:
            logger.warning(
                "%s: keypoints look normalised to [0, 1] per axis and the file records no "
                "resolution. SignSeek needs pixel coordinates (or equal x/y scaling); with a "
                "non-square frame the poses are distorted and embeddings will be degraded.",
                self.path,
            )

    # -- access --------------------------------------------------------------
    def default_person(self) -> int:
        """Person slot with the most valid frames (lowest index on a tie), the
        rule ``vlt extract rtmpose`` uses for its primary signer."""
        return int(np.argmax(self._valid.sum(axis=0)))

    def clip(
        self,
        start: int | None = None,
        end: int | None = None,
        person: int | None = None,
        *,
        warn: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Frames ``start..end`` (**inclusive**, clamped to the file) of one person.

        Args:
            start: First frame (default 0).
            end: Last frame, inclusive (default: the last frame).
            person: Person slot (default :meth:`default_person`).
            warn: Log a warning when the clip has too few body keypoints to embed.

        Returns:
            ``(keypoints (T, 133, 2), scores (T, 133))`` float32. Frames where the
            person is absent are zeros.

        Raises:
            ValueError: If ``person`` is out of range or the range is empty.
        """
        who = self.default_person() if person is None else int(person)
        if not 0 <= who < self.num_persons:
            raise ValueError(
                f"{self.path}: person {who} out of range (file has {self.num_persons} slot(s))"
            )
        first = 0 if start is None else max(int(start), 0)
        last = self.num_frames - 1 if end is None else min(int(end), self.num_frames - 1)
        if first > last:
            raise ValueError(
                f"{self.path}: empty frame range {start}..{end} "
                f"(file has {self.num_frames} frames, end is inclusive)"
            )
        xy = self._xy[first : last + 1, who].copy()
        scores = self._scores[first : last + 1, who].copy()
        if warn and not has_enough_body_points(scores):
            logger.warning(
                "%s frames %d-%d (person %d): fewer than 4 confident body keypoints; "
                "the clip will embed as all zeros",
                self.path,
                first,
                last,
                who,
            )
        return xy, scores
