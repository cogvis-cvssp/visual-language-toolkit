"""Synthetic pose H5 writers shared by the SignSeek tests (torch-free).

Two layouts, as read by :class:`sltk.embedding.signseek.PoseClips`:

* SignSeek: ``keypoints (T, 133, 2)`` pixels + ``keypoint_scores (T, 133)``;
* SLTK RTMPose (``sltk extract rtmpose``, filtered): ``keypoints (T, N, 133, 3)``
  = (x, y, confidence), NaN where a person slot is absent, ``attrs.extractor ==
  "rtmpose"``.
"""

from __future__ import annotations

import numpy as np

# Joint indices that anchor SignSeek's preprocessing (see signseek.preprocessing).
BODY = [0] + list(range(3, 11))
LEFT_WRIST, RIGHT_WRIST, NOSE_TIP = 91, 112, 53


def synth_pose(T: int, seed: int = 0, low_score: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """A pixel-space clip ``(T, 133, 2)`` with scores ``(T, 133)`` in ``[low_score, 1]``."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(100, 400, size=(1, 133, 2))
    kp = (base + np.cumsum(rng.normal(0, 2, size=(T, 133, 2)), 0)).astype(np.float32)
    sc = rng.uniform(low_score, 1.0, size=(T, 133)).astype(np.float32)
    return kp, sc


def write_signseek_h5(path, T: int = 20, seed: int = 0, kp=None, sc=None, **attrs):
    """Write a SignSeek-layout file; returns ``(keypoints, scores)``."""
    import h5py

    if kp is None or sc is None:
        kp, sc = synth_pose(T, seed)
    with h5py.File(path, "w") as f:
        f.attrs["num_frames"] = kp.shape[0]
        for k, v in attrs.items():
            f.attrs[k] = v
        f.create_dataset("keypoints", data=kp)
        f.create_dataset("keypoint_scores", data=sc)
    return kp, sc


def write_rtmpose_h5(
    path,
    T: int = 20,
    N: int = 1,
    seed: int = 0,
    absent: dict[int, list[int]] | None = None,
    kpt_thr: float | None = 0.3,
    fps: float | None = 25.0,
    resolution=(480, 640),
    kp=None,
    filtered: bool = True,
) -> np.ndarray:
    """Write an SLTK RTMPose file; returns the ``(T, N, 133, 3)`` array as written.

    Args:
        absent: ``{slot: [frames]}`` set to NaN (person not detected).
        filtered: ``False`` writes the unfiltered ``person_<i>/`` layout instead.
    """
    import h5py

    if kp is None:
        xy = np.stack([synth_pose(T, seed + i)[0] for i in range(N)], axis=1)  # (T, N, 133, 2)
        sc = np.stack([synth_pose(T, seed + i)[1] for i in range(N)], axis=1)  # (T, N, 133)
        kp = np.concatenate([xy, sc[..., None]], axis=-1).astype(np.float32)
    kp = kp.copy()
    for slot, frames in (absent or {}).items():
        kp[frames, slot] = np.nan
    with h5py.File(path, "w") as f:
        if fps is not None:
            f.attrs["fps"] = fps
        f.attrs["num_frames"] = T
        f.attrs["extractor"] = "rtmpose"
        f.attrs["filter"] = filtered
        if kpt_thr is not None:
            f.attrs["kpt_thr"] = kpt_thr
        if resolution is not None:
            f.attrs["resolution"] = np.array(resolution)
        if filtered:
            f.create_dataset("keypoints", data=kp)
            f.create_dataset("bboxes", data=np.zeros((T, N, 2, 3), dtype=np.float32))
        else:
            for i in range(N):
                grp = f.create_group(f"person_{i}")
                grp.create_dataset("keypoints", data=kp[:, i])
                grp.create_dataset("successful_frames", data=np.arange(T, dtype=np.int32))
    return kp
