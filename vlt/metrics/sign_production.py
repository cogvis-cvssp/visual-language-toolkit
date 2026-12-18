"""Per-clip motion columns of the SOKE (Zuo et al.) protocol; see docs/tutorials/production_eval.md."""

from __future__ import annotations

import math

import numpy as np

from vlt.metrics import dtw

# SMPL-X (144-joint output) indices of the SOKE upper body: neck, shoulders, elbows, wrists, then
# the face keypoints right ear .. nose. The neck comes first: perframe_mpjpe_mm aligns at it.
UPPER_BODY_IDX: list[int] = [12, 16, 17, 18, 19, 20, 21, 59, 58, 57, 56, 55]
FACE_LANDMARK_IDX: list[int] = list(range(76, 127))  # the 51 SMPL-X face landmarks
PARTS = ("body", "lhand", "rhand")
# SOKE calls the plain (centred, not Procrustes-aligned) DTW-JPE "DTW_MPJPE_PA".
SOKE_COLUMN_NAMES = {f"DTW_JPE_{p}": f"DTW_MPJPE_PA_{p}" for p in (*PARTS, "hands")}

# Vanilla SOKE's test-time frame rules (mGPT/data/humanml/load_data.py, configs/soke.yaml); the
# generation cap is 100 tokens x 4 frames.
SOKE_FPS, SOKE_MIN_LEN, SOKE_MAX_LEN, SOKE_UNIT_LEN, SOKE_MAX_GEN_FRAMES = 24, 40, 400, 4, 400


def _soke_rate_frames(num_frames: int, dataset: str, fps: float) -> np.ndarray:
    """How2Sign above 24 fps is subsampled to 24 fps (SOKE's ``sample`` rule); other datasets stay native."""
    idx = np.arange(num_frames)
    if dataset.lower() != "how2sign" or fps <= SOKE_FPS:
        return idx
    count = max(1, int(SOKE_FPS * num_frames / fps))
    step = num_frames / count
    return idx[[int(math.floor(i * step)) for i in range(count)]]


def soke_length_rule(idx: np.ndarray) -> np.ndarray:
    """SOKE's GT length rule: linspace up to 40 or down to 400 frames, else a central crop to a multiple of 4."""
    count = len(idx)
    if count < SOKE_MIN_LEN or count > SOKE_MAX_LEN:
        target = min(max(count, SOKE_MIN_LEN), SOKE_MAX_LEN)
        return idx[np.linspace(0, count - 1, num=target, dtype=int)]
    keep = (count // SOKE_UNIT_LEN) * SOKE_UNIT_LEN
    start = (count - keep) // 2
    return idx[start : start + keep]


def apply_soke_protocol(
    clip: dict[str, np.ndarray], dataset: str, fps: float = 25.0, ref_fps: float | None = None
) -> dict[str, np.ndarray]:
    """Frames vanilla SOKE scores (``dataset``: how2sign / csl / phoenix): rate rule, then a 400-frame
    cap (generated) or :func:`soke_length_rule` (reference).

    ``fps`` / ``ref_fps`` (default ``fps``) are the native rates of the generated and reference
    frames: the How2Sign rule subsamples each once from its own rate, as SOKE does from the CSV fps.
    """
    ref_fps = fps if ref_fps is None else ref_fps
    rst = _soke_rate_frames(len(clip["body_rst"]), dataset, fps)[:SOKE_MAX_GEN_FRAMES]
    ref = soke_length_rule(_soke_rate_frames(len(clip["body_ref"]), dataset, ref_fps))
    return {k: v[rst if k.endswith("_rst") else ref] for k, v in clip.items()}


def all_points(body: np.ndarray, lhand: np.ndarray, rhand: np.ndarray) -> np.ndarray:
    """MaDiS "All" points (T, 1 + 12 + 21 + 21 + 51, 3), pelvis first (the DTW root)."""
    return np.concatenate(
        [body[:, [0, *UPPER_BODY_IDX]], lhand, rhand, body[:, FACE_LANDMARK_IDX]], axis=1
    )


def score_clip(
    clip: dict[str, np.ndarray], pa: bool = False, device: str = "cpu", all_points_dtw: bool = False
) -> dict[str, float]:
    """Motion columns of ``<part>_{rst,ref}`` joints (metres) for body, lhand, rhand.

    ``pa`` adds the DTW-PA-JPE columns (torch on ``device``), ``all_points_dtw`` ``DTW_JPE_all``.
    """
    out: dict[str, float] = {}
    for part, idx in zip(PARTS, (UPPER_BODY_IDX, None, None)):
        rst, ref = clip[f"{part}_rst"], clip[f"{part}_ref"]
        total, path_len = dtw.dtw_accumulate(dtw.cost_matrix_jpe(rst, ref, idx))
        out[f"DTW_JPE_{part}"] = total
        out[f"DTWNORM_{part}"], out[f"DTWGT_{part}"] = total / path_len, total / len(ref)
        if pa:
            out[f"DTW_PAJPE_{part}"] = dtw.dtw_jpe(rst, ref, idx, procrustes=True, device=device)
            if part == "body":
                out["DTW_PAJPE_UBFIT_body"] = dtw.dtw_jpe(
                    rst[:, idx], ref[:, idx], procrustes=True, device=device
                )
        rst_gt = dtw.pad_to_length(rst, len(ref))
        for suffix, pred in (("", rst), ("_GT", rst_gt)):
            out[f"MPJPE{suffix}_{part}"] = dtw.perframe_mpjpe_mm(pred, ref, idx)
            out[f"ACCEL{suffix}_{part}"] = dtw.accel_err_mm(pred, ref, idx)
    if all_points_dtw:
        rst, ref = (all_points(*(clip[f"{p}_{s}"] for p in PARTS)) for s in ("rst", "ref"))
        out["DTW_JPE_all"] = dtw.dtw_jpe(rst, ref, list(range(1, ref.shape[1])))
    for key in [k for k in out if k.endswith("_lhand")]:
        stem = key.removesuffix("lhand")
        out[stem + "hands"] = (out[key] + out[stem + "rhand"]) / 2
    return out


def resample_to_fps(features: np.ndarray, fps: float, target_fps: float = 25.0) -> np.ndarray:
    """Nearest-frame resampling of (T, C) features to ``target_fps`` (SOKE's ``resample_index`` rule)."""
    if abs(fps - target_fps) <= 0.5:
        return features
    count = max(1, int(round(target_fps * len(features) / fps)))
    times = np.minimum(np.arange(count) * (fps / target_fps), len(features) - 1)
    return features[np.floor(times + 0.5).astype(int)]
