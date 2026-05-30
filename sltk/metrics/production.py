"""
Production metrics for sign language generation evaluation.

Includes pose comparison metrics (MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD)
and video quality metrics (SSIM, PSNR, FID).
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# Pose Metrics
# =============================================================================


def mpjpe(
    predictions: np.ndarray,
    references: np.ndarray,
    joint_weights: np.ndarray | None = None,
) -> float:
    """
    Mean Per Joint Position Error.

    Args:
        predictions: Predicted poses, shape (N, C) or (T, N, C)
        references: Reference poses, same shape as predictions
        joint_weights: Optional per-joint weights, shape (N,)

    Returns:
        MPJPE in coordinate units (lower is better)
    """
    predictions, references = _validate_pose_inputs(predictions, references)
    # (T, N, C) -> per-joint L2 distance -> (T, N)
    diff = predictions - references
    # NaN-safe: mask invalid joints
    valid = ~np.isnan(diff).any(axis=-1)  # (T, N)
    dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)  # (T, N)
    dist = np.where(valid, dist, np.nan)

    if joint_weights is not None:
        joint_weights = np.asarray(joint_weights, dtype=np.float64)
        if joint_weights.shape[0] != predictions.shape[1]:
            raise ValueError(
                f"joint_weights length {joint_weights.shape[0]} != num joints {predictions.shape[1]}"
            )
        # True weighted mean: sum(w_i * d_i) / sum(w_i) over valid joints, so the
        # result stays in coordinate units and uniform weights leave it unchanged
        # (consistent with pck/dtw_mje). `dist` is NaN on invalid joints, so
        # nansum skips them and the weight mass only counts valid joints.
        weighted = dist * joint_weights[np.newaxis, :]
        weight_mass = float((valid.astype(np.float64) * joint_weights[np.newaxis, :]).sum())
        return float(np.nansum(weighted) / max(weight_mass, 1e-12))

    return float(np.nanmean(dist))


def pa_mpjpe(
    predictions: np.ndarray,
    references: np.ndarray,
    joint_weights: np.ndarray | None = None,
) -> float:
    """
    Procrustes-Aligned Mean Per Joint Position Error.

    Aligns predictions to references using Procrustes analysis (rotation,
    translation, scale) before computing MPJPE. Useful when absolute
    positioning is not meaningful.

    Args:
        predictions: Predicted poses, shape (N, C) or (T, N, C)
        references: Reference poses, same shape as predictions
        joint_weights: Optional per-joint weights, shape (N,)

    Returns:
        PA-MPJPE in coordinate units (lower is better)
    """
    predictions, references = _validate_pose_inputs(predictions, references)
    T, N, C = predictions.shape

    aligned = np.empty_like(predictions)
    for t in range(T):
        aligned[t] = _procrustes_align(predictions[t], references[t])

    return mpjpe(aligned, references, joint_weights=joint_weights)


def pck(
    predictions: np.ndarray,
    references: np.ndarray,
    threshold: float = 0.05,
    joint_weights: np.ndarray | None = None,
) -> float:
    """
    Percentage of Correct Keypoints.

    Args:
        predictions: Predicted poses, shape (N, C) or (T, N, C)
        references: Reference poses, same shape as predictions
        threshold: Distance threshold for a keypoint to be considered correct
        joint_weights: Optional per-joint weights, shape (N,)

    Returns:
        PCK score (0-1, higher is better)
    """
    predictions, references = _validate_pose_inputs(predictions, references)

    diff = predictions - references
    valid = ~np.isnan(diff).any(axis=-1)  # (T, N)
    dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)
    correct = (dist < threshold) & valid  # (T, N)

    if joint_weights is not None:
        joint_weights = np.asarray(joint_weights, dtype=np.float64)
        weighted_correct = (correct.astype(float) * joint_weights[np.newaxis, :]).sum()
        weighted_valid = (valid.astype(float) * joint_weights[np.newaxis, :]).sum()
        return float(weighted_correct / max(weighted_valid, 1e-12))

    return float(correct.sum() / max(valid.sum(), 1))


def dtw_mje(
    predictions: np.ndarray,
    references: np.ndarray,
    joint_weights: np.ndarray | None = None,
) -> float:
    """
    Dynamic Time Warping Mean Joint Error.

    Handles different-length sequences by aligning them with DTW before
    computing mean joint error.

    Args:
        predictions: Predicted poses, shape (T1, N, C)
        references: Reference poses, shape (T2, N, C)
        joint_weights: Optional per-joint weights, shape (N,)

    Returns:
        DTW-MJE in coordinate units (lower is better)
    """
    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)

    if pred.ndim == 2:
        pred = pred[np.newaxis]
    if ref.ndim == 2:
        ref = ref[np.newaxis]

    if pred.ndim != 3 or ref.ndim != 3:
        raise ValueError("Expected (T, N, C) arrays")
    if pred.shape[1:] != ref.shape[1:]:
        raise ValueError(
            f"Joint/coordinate dimensions must match: {pred.shape[1:]} vs {ref.shape[1:]}"
        )

    T1, T2 = pred.shape[0], ref.shape[0]

    # Build cost matrix: cost[i, j] = mean joint error between frame i and j
    cost = np.empty((T1, T2))
    for i in range(T1):
        for j in range(T2):
            diff = pred[i] - ref[j]
            valid = ~np.isnan(diff).any(axis=-1)
            dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)
            if joint_weights is not None:
                dist = dist * np.asarray(joint_weights, dtype=np.float64)
                valid_w = valid.astype(float) * np.asarray(joint_weights)
                cost[i, j] = dist[valid].sum() / max(valid_w.sum(), 1e-12)
            else:
                cost[i, j] = dist[valid].mean() if valid.any() else 0.0

    # Try fast DTW via dtaidistance, fall back to numpy
    path = _dtw_path(cost)

    # Mean cost along optimal path
    total = sum(cost[i, j] for i, j in path)
    return float(total / len(path))


def ape(
    predictions: np.ndarray,
    references: np.ndarray,
) -> np.ndarray:
    """
    Average Position Error per frame.

    Args:
        predictions: Predicted poses, shape (T, N, C)
        references: Reference poses, shape (T, N, C)

    Returns:
        Array of shape (T,) with per-frame average error
    """
    predictions, references = _validate_pose_inputs(predictions, references)

    diff = predictions - references
    valid = ~np.isnan(diff).any(axis=-1)  # (T, N)
    dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)  # (T, N)
    dist = np.where(valid, dist, np.nan)

    # Mean over joints per frame
    return np.nanmean(dist, axis=1)  # (T,)


def fgd(
    predictions: list[np.ndarray],
    references: list[np.ndarray],
) -> float:
    """
    Frechet Gesture Distance.

    Corpus-level metric analogous to FID but for pose sequences.
    Each input is a list of pose sequences (T, N, C).

    Args:
        predictions: List of predicted pose arrays, each (T, N, C)
        references: List of reference pose arrays, each (T, N, C)

    Returns:
        FGD score (lower is better)
    """
    from scipy import linalg

    def _extract_features(sequences: list[np.ndarray]) -> np.ndarray:
        features = []
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.float64)
            if seq.ndim == 2:
                seq = seq[np.newaxis]
            # Flatten joints+coords: (T, N*C)
            flat = seq.reshape(seq.shape[0], -1)
            # Replace NaN with 0 for statistics
            flat = np.nan_to_num(flat, nan=0.0)
            # Feature: concat(mean, std) over time
            feat = np.concatenate([flat.mean(axis=0), flat.std(axis=0)])
            features.append(feat)
        return np.array(features)

    feat_pred = _extract_features(predictions)
    feat_ref = _extract_features(references)

    mu_pred, sigma_pred = feat_pred.mean(axis=0), np.cov(feat_pred, rowvar=False)
    mu_ref, sigma_ref = feat_ref.mean(axis=0), np.cov(feat_ref, rowvar=False)

    # Ensure 2D covariance
    if sigma_pred.ndim == 0:
        sigma_pred = np.array([[sigma_pred]])
    if sigma_ref.ndim == 0:
        sigma_ref = np.array([[sigma_ref]])

    diff = mu_pred - mu_ref

    # Stable sqrt of product of covariances
    eps = np.eye(sigma_pred.shape[0]) * 1e-6
    covmean = linalg.sqrtm((sigma_pred + eps) @ (sigma_ref + eps))
    # Numerical stability: take real part
    if np.iscomplexobj(covmean):
        covmean = np.real(covmean)

    fgd_val = diff @ diff + np.trace(sigma_pred + sigma_ref - 2.0 * covmean)
    return float(np.maximum(fgd_val, 0.0))


# =============================================================================
# Video Quality Metrics
# =============================================================================


def _infer_data_range(image: np.ndarray) -> float:
    """Infer a robust dynamic range from dtype/values.

    255 for uint8, otherwise the observed max-min (falling back to 1.0 for a
    uniform image so the range is never 0). Shared by :func:`ssim` and
    :func:`psnr` so both treat normalized float frames consistently.
    """
    if image.dtype == np.uint8:
        return 255.0
    data_range = float(image.max() - image.min())
    return data_range if data_range != 0 else 1.0


def ssim(image1: np.ndarray, image2: np.ndarray) -> float:
    """
    Structural Similarity Index between two images.

    Args:
        image1: First image array (H, W) or (H, W, C)
        image2: Second image array, same shape

    Returns:
        SSIM score (0-1, higher is better)
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        raise ImportError("scikit-image required: pip install sltk[metrics-video]")

    multichannel = image1.ndim == 3
    # Use dtype-based data_range for robustness (avoids 0 range for uniform images)
    data_range = _infer_data_range(image1)
    return float(
        structural_similarity(
            image1,
            image2,
            channel_axis=2 if multichannel else None,
            data_range=data_range,
        )
    )


def ssim_video(frames1: np.ndarray, frames2: np.ndarray) -> float:
    """
    Mean SSIM over paired video frames.

    Args:
        frames1: First video, shape (T, H, W) or (T, H, W, C)
        frames2: Second video, same shape

    Returns:
        Mean SSIM across frames
    """
    if frames1.shape[0] != frames2.shape[0]:
        raise ValueError(f"Frame count mismatch: {frames1.shape[0]} vs {frames2.shape[0]}")
    scores = [ssim(frames1[t], frames2[t]) for t in range(frames1.shape[0])]
    return float(np.mean(scores))


def psnr(image1: np.ndarray, image2: np.ndarray, data_range: float | None = None) -> float:
    """
    Peak Signal-to-Noise Ratio between two images.

    Args:
        image1: First image array
        image2: Second image array
        data_range: Dynamic range of the images. If None (default), it is
            auto-detected from dtype/values the same way :func:`ssim` does
            (255 for uint8, else max-min), so float frames in [0, 1] are not
            silently scored against a peak of 255.

    Returns:
        PSNR in dB (higher is better)
    """
    try:
        from skimage.metrics import peak_signal_noise_ratio
    except ImportError:
        raise ImportError("scikit-image required: pip install sltk[metrics-video]")

    if data_range is None:
        data_range = _infer_data_range(image1)
    return float(peak_signal_noise_ratio(image1, image2, data_range=data_range))


def psnr_video(
    frames1: np.ndarray,
    frames2: np.ndarray,
    data_range: float | None = None,
) -> float:
    """
    Mean PSNR over paired video frames.

    Args:
        frames1: First video, shape (T, H, W) or (T, H, W, C)
        frames2: Second video, same shape
        data_range: Dynamic range of the images. If None (default), each frame's
            range is auto-detected (see :func:`psnr`).

    Returns:
        Mean PSNR across frames (dB)
    """
    if frames1.shape[0] != frames2.shape[0]:
        raise ValueError(f"Frame count mismatch: {frames1.shape[0]} vs {frames2.shape[0]}")
    scores = [psnr(frames1[t], frames2[t], data_range=data_range) for t in range(frames1.shape[0])]
    return float(np.mean(scores))


def fid(
    predictions_path: str,
    references_path: str,
    batch_size: int = 50,
    device: str = "cpu",
    dims: int = 2048,
) -> float:
    """
    Frechet Inception Distance between two sets of images.

    Args:
        predictions_path: Directory of generated images
        references_path: Directory of reference images
        batch_size: Batch size for Inception forward pass
        device: Torch device ('cpu' or 'cuda')
        dims: Feature dimensionality (default 2048 for Inception v3)

    Returns:
        FID score (lower is better)
    """
    try:
        from pytorch_fid import fid_score
    except ImportError:
        raise ImportError("pytorch-fid required: pip install sltk[metrics-video]")

    return float(
        fid_score.calculate_fid_given_paths(
            [predictions_path, references_path],
            batch_size=batch_size,
            device=device,
            dims=dims,
        )
    )


# =============================================================================
# Wrapper
# =============================================================================


def production_metrics(
    predictions: np.ndarray,
    references: np.ndarray,
    metrics: list[str] | None = None,
    pck_threshold: float = 0.05,
    joint_weights: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute production (pose) metrics.

    Args:
        predictions: Predicted poses (T, N, C) or PoseSequence
        references: Reference poses (T, N, C) or PoseSequence
        metrics: Which metrics to compute. Default: ['mpjpe', 'pa_mpjpe', 'pck'].
                 Options: 'mpjpe', 'pa_mpjpe', 'pck', 'dtw_mje', 'ape_mean'
        pck_threshold: Distance threshold for PCK
        joint_weights: Optional per-joint weights, shape (N,)

    Returns:
        Dictionary of metric names to scores
    """
    # Handle PoseSequence input
    predictions = _extract_pose_data(predictions)
    references = _extract_pose_data(references)

    if metrics is None:
        metrics = ["mpjpe", "pa_mpjpe", "pck"]

    results = {}

    dispatch = {
        "mpjpe": lambda: mpjpe(predictions, references, joint_weights=joint_weights),
        "pa_mpjpe": lambda: pa_mpjpe(predictions, references, joint_weights=joint_weights),
        "pck": lambda: pck(
            predictions, references, threshold=pck_threshold, joint_weights=joint_weights
        ),
        "dtw_mje": lambda: dtw_mje(predictions, references, joint_weights=joint_weights),
        # nanmean so a single all-NaN (dropped) frame does not poison the scalar,
        # consistent with mpjpe's NaN handling.
        "ape_mean": lambda: float(np.nanmean(ape(predictions, references))),
    }

    for m in metrics:
        if m in dispatch:
            results[m] = dispatch[m]()

    return results


# =============================================================================
# Internal Helpers
# =============================================================================


def _validate_pose_inputs(
    predictions: np.ndarray, references: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize pose array shapes to (T, N, C)."""
    predictions = np.asarray(predictions, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)

    if predictions.ndim == 2:
        predictions = predictions[np.newaxis]
    if references.ndim == 2:
        references = references[np.newaxis]

    if predictions.ndim != 3 or references.ndim != 3:
        raise ValueError("Expected (T, N, C) or (N, C) arrays")
    if predictions.shape != references.shape:
        raise ValueError(f"Shape mismatch: {predictions.shape} vs {references.shape}")

    return predictions, references


def _procrustes_align(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    Align pred to ref via Procrustes (rotation, translation, scale).

    Args:
        pred: (N, C) predicted keypoints
        ref: (N, C) reference keypoints

    Returns:
        Aligned prediction (N, C)
    """
    # Mask to joints valid in both
    valid = ~(np.isnan(pred).any(axis=-1) | np.isnan(ref).any(axis=-1))
    if valid.sum() < 3:
        return pred  # Not enough points for alignment

    p = pred[valid]
    r = ref[valid]

    # Center
    mu_p = p.mean(axis=0)
    mu_r = r.mean(axis=0)
    p_c = p - mu_p
    r_c = r - mu_r

    # Scale
    s_p = np.sqrt((p_c**2).sum())
    s_r = np.sqrt((r_c**2).sum())
    if s_p < 1e-12 or s_r < 1e-12:
        return pred

    p_c /= s_p
    r_c /= s_r

    # Rotation via SVD
    U, _, Vt = np.linalg.svd(r_c.T @ p_c)
    # Correct reflection
    d = np.linalg.det(U @ Vt)
    S = np.eye(U.shape[0])
    S[-1, -1] = np.sign(d)
    R = U @ S @ Vt

    # Apply: scale * (pred - mu_p) @ R^T + mu_r
    result = pred.copy()
    valid_pred = pred[valid]
    aligned = (s_r / s_p) * (valid_pred - mu_p) @ R.T + mu_r
    result[valid] = aligned

    return result


def _dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    """
    Compute DTW optimal path given a cost matrix.

    Uses Sakoe-Chiba band for efficiency. Falls back to full DTW
    if dtaidistance is not available.

    Args:
        cost: Cost matrix of shape (T1, T2)

    Returns:
        List of (i, j) index pairs along optimal path
    """
    T1, T2 = cost.shape
    # Sakoe-Chiba band width
    band = max(T1, T2) // 4 + 1

    # Accumulated cost matrix
    D = np.full((T1, T2), np.inf)
    D[0, 0] = cost[0, 0]

    for i in range(T1):
        for j in range(max(0, i - band), min(T2, i + band + 1)):
            if i == 0 and j == 0:
                continue
            candidates = []
            if i > 0:
                candidates.append(D[i - 1, j])
            if j > 0:
                candidates.append(D[i, j - 1])
            if i > 0 and j > 0:
                candidates.append(D[i - 1, j - 1])
            D[i, j] = cost[i, j] + min(candidates)

    # Traceback
    path = [(T1 - 1, T2 - 1)]
    i, j = T1 - 1, T2 - 1
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            candidates = [
                (D[i - 1, j - 1], i - 1, j - 1),
                (D[i - 1, j], i - 1, j),
                (D[i, j - 1], i, j - 1),
            ]
            _, i, j = min(candidates, key=lambda x: x[0])
        path.append((i, j))

    path.reverse()
    return path


def _extract_pose_data(data) -> np.ndarray:
    """Extract numpy array from PoseSequence or return as-is."""
    if hasattr(data, "data") and isinstance(data.data, np.ndarray):
        return data.data
    return np.asarray(data, dtype=np.float64)
