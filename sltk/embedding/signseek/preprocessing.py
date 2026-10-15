# Ported from SignSeek (https://github.com/sobhanasasi/SignSeek, commit e5b5151):
# datasets.py (load_part_kp, crop_scale, get_face_indices) and
# run_dir_retrieval.py (_load_part_kp, _crop_scale).
"""SignSeek pose preprocessing: RTMPose COCO-WholeBody-133 keypoints of one clip
to the four articulator arrays the encoder takes.

Numpy-only (torch-free). The arithmetic is that of the original, applied to the
whole clip at once instead of frame by frame:

* parts: ``body`` (9 joints), ``left`` / ``right`` hand (21), ``face_all`` (18);
* hands are made wrist-relative and the face nose-tip-relative, in pixels, per
  frame;
* ``body`` is normalised to ``[-1, 1]`` by one clip-level bounding box over all
  frames and joints with confidence above :data:`CONF_THRESHOLD`; hands and face
  are divided by the *same* scale (they are already relative, so no shift);
* joints with confidence ``<= CONF_THRESHOLD`` are zeroed entirely.

The normalisation is invariant to translation and *uniform* scale only, so
keypoints must be in pixels (or scaled equally in x and y).
"""

from __future__ import annotations

import numpy as np

#: Joints with confidence <= this are zeroed (SignSeek's value; SLTK's RTMPose
#: extraction default ``kpt_thr`` is 0.5, so extract with ``--kpt-thr 0.3``).
CONF_THRESHOLD = 0.3
#: Clips longer than this are subsampled (the original's ``max_frames``).
MAX_FRAMES = 256
NUM_KEYPOINTS = 133

# COCO-WholeBody-133 index subsets (0-based).
BODY_INDEX = [0] + list(range(3, 11))  # nose, ears, shoulders, elbows, wrists (9)
LEFT_HAND_INDEX = list(range(91, 112))  # 21; wrist first
RIGHT_HAND_INDEX = list(range(112, 133))  # 21; wrist first
# 9 contour points (every other of 23..39) + 8 inner-lip points + nose tip (53).
# The nose tip must stay LAST: it is the per-frame face origin.
FACE_INDEX = list(range(23, 40))[::2] + list(range(83, 91)) + [53]

#: Array names and joint counts of the preprocessed clip.
PART_JOINTS = {"body": 9, "left": 21, "right": 21, "face_all": 18}


def sample_frames(num_frames: int, max_frames: int = MAX_FRAMES) -> np.ndarray:
    """Frame indices to use for a clip of ``num_frames`` frames.

    All frames when ``num_frames <= max_frames``. Longer clips are subsampled
    deterministically with evenly spaced indices
    (``linspace(0, T - 1, max_frames)``, rounded). The original draws a random
    sorted sample instead; a library call must be reproducible, and clips of up
    to 256 frames (all of WLASL) are unaffected.
    """
    if num_frames < 0:
        raise ValueError(f"num_frames must be >= 0, got {num_frames}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if num_frames <= max_frames:
        return np.arange(num_frames)
    idx = np.rint(np.linspace(0, num_frames - 1, max_frames)).astype(np.int64)
    return np.unique(idx)


def split_keypoints(keypoints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a ``(T, 133, 3)`` array of ``(x, y, confidence)`` into
    ``(xy (T, 133, 2), scores (T, 133))``, both float32.

    Non-finite values (an absent person is NaN in SLTK RTMPose files) become 0,
    so such joints have confidence 0 and are zeroed by :func:`preprocess_clip`.
    """
    arr = np.asarray(keypoints)
    if arr.ndim != 3 or arr.shape[1] != NUM_KEYPOINTS or arr.shape[2] != 3:
        raise ValueError(f"Expected keypoints of shape (T, 133, 3), got {arr.shape}")
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return arr[..., :2], arr[..., 2]


def as_xy_scores(
    keypoints: np.ndarray, scores: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a clip given either as ``(T, 133, 3)`` (x, y, confidence; the
    RTMPose extractor's layout) or as ``keypoints (T, 133, 2)`` plus ``scores
    (T, 133)`` into ``(xy (T, 133, 2), scores (T, 133))`` float32, with
    non-finite values zeroed."""
    if scores is None:
        return split_keypoints(keypoints)
    xy = np.nan_to_num(np.asarray(keypoints, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.nan_to_num(np.asarray(scores, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return xy, conf


def has_enough_body_points(scores: np.ndarray) -> bool:
    """Whether a clip's ``(T, 133)`` scores have at least 4 body joints above
    :data:`CONF_THRESHOLD` (otherwise :func:`preprocess_clip` returns zeros)."""
    body = np.asarray(scores)[:, BODY_INDEX]
    return int((body > CONF_THRESHOLD).sum()) >= 4


def preprocess_clip(keypoints: np.ndarray, scores: np.ndarray) -> dict[str, np.ndarray]:
    """Preprocess one clip.

    Args:
        keypoints: ``(T, 133, 2)`` pixel x, y.
        scores: ``(T, 133)`` confidences.

    Returns:
        ``{"body": (T, 9, 3), "left": (T, 21, 3), "right": (T, 21, 3),
        "face_all": (T, 18, 3)}``, float32, channels ``(x, y, confidence)``.
        With fewer than 4 body joints above the threshold in the whole clip (or
        a zero-size bounding box) every array is zero.

    Raises:
        ValueError: on bad shapes or an empty clip (``T == 0``).
    """
    skel = np.asarray(keypoints, dtype=np.float32)
    conf = np.asarray(scores, dtype=np.float32)
    if skel.ndim != 3 or skel.shape[1:] != (NUM_KEYPOINTS, 2):
        raise ValueError(f"Expected keypoints of shape (T, 133, 2), got {skel.shape}")
    if conf.shape != skel.shape[:2]:
        raise ValueError(f"Expected scores of shape {skel.shape[:2]}, got {conf.shape}")
    if skel.shape[0] == 0:
        raise ValueError("Cannot preprocess an empty clip (0 frames)")

    thr = CONF_THRESHOLD
    body_xy = skel[:, BODY_INDEX]
    body_c = conf[:, BODY_INDEX]
    left_xy = skel[:, LEFT_HAND_INDEX] - skel[:, LEFT_HAND_INDEX[:1]]
    right_xy = skel[:, RIGHT_HAND_INDEX] - skel[:, RIGHT_HAND_INDEX[:1]]
    face_xy = skel[:, FACE_INDEX] - skel[:, FACE_INDEX[-1:]]

    body, scale = _crop_scale(np.concatenate([body_xy, body_c[..., None]], axis=-1), thr)
    out = {"body": body.astype(np.float32)}
    for name, xy, idx in (
        ("left", left_xy, LEFT_HAND_INDEX),
        ("right", right_xy, RIGHT_HAND_INDEX),
        ("face_all", face_xy, FACE_INDEX),
    ):
        result = np.concatenate([xy, conf[:, idx][..., None]], axis=-1)
        if scale == 0:
            result = np.zeros(result.shape)
        else:
            result[..., :2] = result[..., :2] / scale
            result = np.clip(result, -1, 1)
            result[result[..., 2] <= thr] = 0
        out[name] = result.astype(np.float32)
    return out


def _crop_scale(motion: np.ndarray, thr: float):
    """Normalise ``motion`` ``(T, J, 3)`` to ``[-1, 1]`` by its clip-level box.

    Returns ``(normalised, scale)``; ``scale`` is 0 when fewer than 4 joints are
    above ``thr`` or the box is degenerate (everything is then zero).
    """
    result = motion.copy()
    valid_coords = motion[motion[..., 2] > thr][:, :2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape), 0
    xmin = valid_coords[:, 0].min()
    xmax = valid_coords[:, 0].max()
    ymin = valid_coords[:, 1].min()
    ymax = valid_coords[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin)
    if scale == 0:
        return np.zeros(motion.shape), 0
    xs = (xmin + xmax - scale) / 2
    ys = (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    result = np.clip(result, -1, 1)  # also clips confidences above 1
    result[result[..., 2] <= thr] = 0  # zero the whole joint
    return result, scale
