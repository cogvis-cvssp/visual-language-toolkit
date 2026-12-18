"""DTW and per-frame joint errors of the SOKE (Zuo et al.) protocol, bit-exact (operation order kept).

Joints in metres. Not :func:`vlt.metrics.production.dtw_mje`: see docs/tutorials/production_eval.md.
"""

from __future__ import annotations

import numpy as np

MIN_VARIANCE = 1e-12  # Procrustes source-variance floor: degenerate frames give 0, not NaN


def rigid_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Similarity-align ``source`` (N, 3) onto ``target`` (N, 3) (Umeyama: scale, rotation, translation)."""
    source, target = _at_least_float32(source), _at_least_float32(target)
    centroid_src = np.mean(source, axis=0)
    centroid_tgt = np.mean(target, axis=0)
    cov = np.dot(np.transpose(source - centroid_src), target - centroid_tgt) / len(source)
    u, s, v = np.linalg.svd(cov)
    rot = np.dot(np.transpose(v), np.transpose(u))
    if np.linalg.det(rot) < 0:
        s[-1] = -s[-1]
        v[2] = -v[2]
        rot = np.dot(np.transpose(v), np.transpose(u))
    scale = 1 / max(np.var(source, axis=0).sum(), MIN_VARIANCE) * np.sum(s)
    trans = -np.dot(scale * rot, np.transpose(centroid_src)) + np.transpose(centroid_tgt)
    return np.transpose(np.dot(scale * rot, np.transpose(source))) + trans


def _at_least_float32(x: np.ndarray) -> np.ndarray:
    """float16 joints are upcast so differences keep their precision; wider dtypes are untouched."""
    x = np.asarray(x)
    return x.astype(np.float32) if x.dtype == np.float16 else x


def _prefix(pred: np.ndarray, ref: np.ndarray, joint_idx: list[int] | None):
    """Both sides on their overlapping frames and the scored joints."""
    num_frames = min(len(pred), len(ref))
    a, b = _at_least_float32(pred)[:num_frames], _at_least_float32(ref)[:num_frames]
    return (a, b) if joint_idx is None else (a[:, joint_idx], b[:, joint_idx])


def perframe_mpjpe_mm(
    pred: np.ndarray, ref: np.ndarray, joint_idx: list[int] | None = None
) -> float:
    """Root-aligned MPJPE in mm on the overlapping prefix; ⚠ the root is ``joint_idx[0]`` (SOKE quirk)."""
    a, b = _prefix(pred, ref, joint_idx)
    a = a - a[:, :1] + b[:, :1]
    mean = np.sqrt(((a - b) ** 2).sum(-1)).mean()
    return float(mean * mean.dtype.type(1000.0))


def accel_err_mm(pred: np.ndarray, ref: np.ndarray, joint_idx: list[int] | None = None) -> float:
    """Mean joint acceleration error in mm on the overlapping prefix; ⚠ 0 under 3 frames (SOKE)."""
    a, b = _prefix(pred, ref, joint_idx)
    if len(a) < 3:
        return 0.0
    accel_a = a[:-2] - 2 * a[1:-1] + a[2:]
    accel_b = b[:-2] - 2 * b[1:-1] + b[2:]
    mean = np.sqrt(((accel_a - accel_b) ** 2).sum(-1)).mean()
    return float(mean * mean.dtype.type(1000.0))


def pad_to_length(seq: np.ndarray, length: int) -> np.ndarray:
    """(T, ...) -> (length, ...): repeat the last frame, or truncate."""
    return np.concatenate([seq[:length], np.repeat(seq[-1:], max(0, length - len(seq)), axis=0)])


def cost_matrix_jpe(
    pred: np.ndarray, ref: np.ndarray, joint_idx: list[int] | None = None, row_chunk: int = 128
) -> np.ndarray:
    """(T1, T2) mean joint error after centring every frame on joint 0 of the FULL skeleton."""
    pred, ref = _at_least_float32(pred), _at_least_float32(ref)
    pred_c = pred - pred[:, :1]
    ref_c = ref - ref[:, :1]
    if joint_idx is not None:
        pred_c, ref_c = pred_c[:, joint_idx], ref_c[:, joint_idx]
    out = np.empty((len(pred_c), len(ref_c)))
    for start in range(0, len(pred_c), row_chunk):
        diff = pred_c[start : start + row_chunk, None] - ref_c[None, :]  # (r, T2, J, 3)
        out[start : start + row_chunk] = np.sqrt((diff**2).sum(-1)).mean(-1)
    return out


def dtw_accumulate(cost: np.ndarray) -> tuple[float, int]:
    """(Total DTW cost, steps on the optimal path) of a (T1, T2) cost matrix; ties prefer diagonal, up, left."""
    if not cost.size:
        raise ValueError("DTW needs non-empty sequences")
    num_rows, num_cols = cost.shape
    acc = np.zeros((num_rows + 1, num_cols + 1))  # padded accumulated cost
    acc[0, 1:] = np.inf
    acc[1:, 0] = np.inf
    acc[1:, 1:] = cost
    for diag in range(num_rows + num_cols - 1):  # vectorised along anti-diagonals
        i = np.arange(max(0, diag - num_cols + 1), min(diag, num_rows - 1) + 1)
        j = diag - i
        acc[i + 1, j + 1] += np.minimum(np.minimum(acc[i, j], acc[i + 1, j]), acc[i, j + 1])
    i, j, steps = num_rows - 1, num_cols - 1, 1
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            move = int(np.argmin((acc[i, j], acc[i, j + 1], acc[i + 1, j])))
            i, j = (i - 1, j - 1) if move == 0 else (i - 1, j) if move == 1 else (i, j - 1)
        steps += 1
    return float(acc[-1, -1]), steps


def dtw_jpe(
    pred: np.ndarray,
    ref: np.ndarray,
    joint_idx: list[int] | None = None,
    procrustes: bool = False,
    device: str = "cpu",
) -> float:
    """DTW path sum (metres) of (T1, J, 3) ``pred`` against (T2, J, 3) ``ref``, scored on ``joint_idx``.

    ``procrustes``: False = DTW-JPE (frames centred on joint 0), True = DTW-PA-JPE (per-pair
    Procrustes on all joints, torch on ``device``). ⚠ One NaN joint gives NaN, as in SOKE (PA: LinAlgError).
    """
    if procrustes:
        from vlt.metrics.dtw_pa import cost_matrix_pa

        return dtw_accumulate(cost_matrix_pa(pred, ref, joint_idx, device=device))[0]
    return dtw_accumulate(cost_matrix_jpe(pred, ref, joint_idx))[0]
