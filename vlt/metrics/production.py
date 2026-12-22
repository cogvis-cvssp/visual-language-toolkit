"""
Production metrics for sign language generation evaluation.

Includes pose comparison metrics (MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD)
and video quality metrics (SSIM, PSNR, FID).
"""

from __future__ import annotations

import numpy as np

from vlt.exceptions import MetricsError
from vlt.metrics.registry import PRODUCTION_METRICS, register_metric

# =============================================================================
# Pose Metrics
# =============================================================================


@register_metric("mpjpe", kind="production")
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
            raise MetricsError(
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


@register_metric("pa_mpjpe", kind="production")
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


@register_metric("pck", kind="production")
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


@register_metric("dtw_mje", kind="production")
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
        raise MetricsError("Expected (T, N, C) arrays")
    if pred.shape[1:] != ref.shape[1:]:
        raise MetricsError(
            f"Joint/coordinate dimensions must match: {pred.shape[1:]} vs {ref.shape[1:]}"
        )

    T1, T2 = pred.shape[0], ref.shape[0]

    if T1 == 0 or T2 == 0:
        # No frames to align on at least one side: undefined error. Return NaN
        # consistently with mpjpe's empty/all-invalid behavior.
        return float("nan")

    # Build cost matrix: cost[i, j] = mean joint error between frame i and j.
    # An all-NaN frame-pair (no jointly-valid joints) gets cost NaN -- NOT 0.0 --
    # so it is excluded from the path mean rather than rewarded as a perfect
    # match. This mirrors mpjpe, where an all-invalid frame becomes NaN and is
    # dropped by nanmean instead of counting as zero error.
    cost = np.empty((T1, T2))
    for i in range(T1):
        for j in range(T2):
            diff = pred[i] - ref[j]
            valid = ~np.isnan(diff).any(axis=-1)
            dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)
            if joint_weights is not None:
                dist = dist * np.asarray(joint_weights, dtype=np.float64)
                valid_w = valid.astype(float) * np.asarray(joint_weights)
                cost[i, j] = (
                    dist[valid].sum() / max(valid_w.sum(), 1e-12) if valid.any() else np.nan
                )
            else:
                cost[i, j] = dist[valid].mean() if valid.any() else np.nan

    # DTW alignment is driven by a finite cost matrix; treat any all-NaN cells
    # as 0.0 for the *alignment* decision (so the warping path can still pass
    # through them when forced) but exclude them from the reported mean below.
    align_cost = np.where(np.isnan(cost), 0.0, cost)
    path = _dtw_path(align_cost)

    # Mean cost along optimal path, excluding all-NaN frame-pairs (nanmean
    # policy). If every cell on the path is NaN, the result is NaN.
    path_costs = np.array([cost[i, j] for i, j in path], dtype=np.float64)
    if np.all(np.isnan(path_costs)):
        return float("nan")
    return float(np.nanmean(path_costs))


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

    if predictions.shape[0] == 0:
        # No frames -> empty per-frame error array (avoids nanmean-of-empty warns).
        return np.empty((0,), dtype=np.float64)

    diff = predictions - references
    valid = ~np.isnan(diff).any(axis=-1)  # (T, N)
    dist = np.linalg.norm(np.where(np.isnan(diff), 0.0, diff), axis=-1)  # (T, N)
    dist = np.where(valid, dist, np.nan)

    # Mean over joints per frame. A frame with all joints invalid yields NaN for
    # that frame (suppress the expected all-NaN-slice warning).
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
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

    if len(predictions) < 2 or len(references) < 2:
        # np.cov of a single sample is degenerate (rank 0), which surfaces later
        # as a cryptic sqrtm LinAlgError. Fail early with a clear message.
        raise MetricsError(
            "fgd requires at least 2 pose sequences per set to estimate a "
            f"covariance (got {len(predictions)} predictions, "
            f"{len(references)} references)."
        )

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

    # Frechet distance: ||mu1 - mu2||^2 + Tr(C1 + C2 - 2 sqrt(C1 C2)).
    # A small diagonal offset keeps the product positive-definite so sqrtm is
    # numerically stable for low-rank / near-singular covariances.
    eps = np.eye(sigma_pred.shape[0]) * 1e-6
    covmean = linalg.sqrtm((sigma_pred + eps) @ (sigma_ref + eps))
    # sqrtm can return tiny imaginary components from round-off even when the
    # product is real-symmetric-PSD; discard them after checking they are small.
    if np.iscomplexobj(covmean):
        if not np.allclose(covmean.imag, 0.0, atol=1e-3):
            # Re-symmetrize to recover a real sqrt rather than silently dropping
            # a meaningful imaginary part.
            offset = np.eye(sigma_pred.shape[0]) * eps[0, 0]
            covmean = linalg.sqrtm((sigma_pred + offset) @ (sigma_ref + offset))
        covmean = np.real(covmean)

    fgd_val = diff @ diff + np.trace(sigma_pred + sigma_ref - 2.0 * covmean)
    return float(np.maximum(fgd_val, 0.0))


# =============================================================================
# Video Quality Metrics
# =============================================================================


def _infer_data_range(*images: np.ndarray) -> float:
    """Infer a robust dynamic range from dtype/values across all given images.

    255 for uint8 (the canonical 8-bit peak), otherwise the combined max-min
    over every supplied image (falling back to 1.0 when the range is 0 so it is
    never degenerate). Inferring from *both* images -- not just the first -- makes
    :func:`ssim` and :func:`psnr` argument-order-independent and avoids scoring a
    narrow-range float prediction against an inflated peak (which produces
    negative / nonsensical PSNR).
    """
    if all(img.dtype == np.uint8 for img in images):
        return 255.0
    lo = min(float(img.min()) for img in images)
    hi = max(float(img.max()) for img in images)
    data_range = hi - lo
    return data_range if data_range != 0 else 1.0


def _check_ssim_window(image: np.ndarray, win_size: int = 7) -> None:
    """Raise a clear error if an image is smaller than the SSIM window.

    skimage's ``structural_similarity`` otherwise fails deep inside with an
    opaque message when ``min(H, W) < win_size``.
    """
    spatial = image.shape[:2]
    if min(spatial) < win_size:
        raise MetricsError(
            f"Image spatial dims {spatial} are smaller than the SSIM window "
            f"({win_size}x{win_size}); provide images at least {win_size}px on "
            "each side."
        )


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
        raise ImportError(
            "scikit-image required: pip install visual-language-toolkit[metrics-video]"
        )

    _check_ssim_window(image1)
    multichannel = image1.ndim == 3
    # Infer data_range from BOTH images so the score is argument-order-independent
    # and correct for narrow-range float predictions.
    data_range = _infer_data_range(image1, image2)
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

    A single ``data_range`` is inferred from BOTH full videos and applied to
    every frame so per-frame SSIM values are comparable.

    Args:
        frames1: First video, shape (T, H, W) or (T, H, W, C)
        frames2: Second video, same shape

    Returns:
        Mean SSIM across frames
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        raise ImportError(
            "scikit-image required: pip install visual-language-toolkit[metrics-video]"
        )

    if frames1.shape[0] != frames2.shape[0]:
        raise MetricsError(f"Frame count mismatch: {frames1.shape[0]} vs {frames2.shape[0]}")
    if frames1.shape[0] == 0:
        return float("nan")
    _check_ssim_window(frames1[0])
    multichannel = frames1.ndim == 4
    data_range = _infer_data_range(frames1, frames2)
    scores = [
        structural_similarity(
            frames1[t],
            frames2[t],
            channel_axis=2 if multichannel else None,
            data_range=data_range,
        )
        for t in range(frames1.shape[0])
    ]
    return float(np.mean(scores))


def psnr(image1: np.ndarray, image2: np.ndarray, data_range: float | None = None) -> float:
    """
    Peak Signal-to-Noise Ratio between two images.

    Args:
        image1: First image array
        image2: Second image array
        data_range: Dynamic range of the images. If None (default), it is
            auto-detected from dtype/values of BOTH images the same way
            :func:`ssim` does (255 for uint8, else combined max-min), so float
            frames in [0, 1] are not silently scored against a peak of 255 and
            the result does not depend on argument order.

    Returns:
        PSNR in dB (higher is better)
    """
    try:
        from skimage.metrics import peak_signal_noise_ratio
    except ImportError:
        raise ImportError(
            "scikit-image required: pip install visual-language-toolkit[metrics-video]"
        )

    if data_range is None:
        data_range = _infer_data_range(image1, image2)
    return float(peak_signal_noise_ratio(image1, image2, data_range=data_range))


def psnr_video(
    frames1: np.ndarray,
    frames2: np.ndarray,
    data_range: float | None = None,
) -> float:
    """
    Mean PSNR over paired video frames.

    When ``data_range`` is None, a single range is inferred from BOTH full
    videos and applied to every frame so per-frame dB are directly comparable
    (rather than re-inferring a different peak per frame).

    Args:
        frames1: First video, shape (T, H, W) or (T, H, W, C)
        frames2: Second video, same shape
        data_range: Dynamic range of the images. If None (default), inferred
            once from both videos (see :func:`psnr`).

    Returns:
        Mean PSNR across frames (dB)
    """
    if frames1.shape[0] != frames2.shape[0]:
        raise MetricsError(f"Frame count mismatch: {frames1.shape[0]} vs {frames2.shape[0]}")
    if frames1.shape[0] == 0:
        return float("nan")
    if data_range is None:
        data_range = _infer_data_range(frames1, frames2)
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
        raise ImportError(
            "pytorch-fid required: pip install visual-language-toolkit[metrics-video]"
        )

    import glob
    import os

    # FID estimates a covariance over the Inception features; a single image per
    # set is degenerate (np.cov rank 0 -> cryptic sqrtm LinAlgError downstream).
    # Validate up front with a clear message.
    exts = ("png", "jpg", "jpeg", "bmp", "tiff", "webp")
    for label, path in (("predictions", predictions_path), ("references", references_path)):
        if not os.path.isdir(path):
            raise MetricsError(f"fid {label}_path is not a directory: {path!r}")
        n = sum(len(glob.glob(os.path.join(path, f"*.{e}"))) for e in exts)
        if n < 2:
            raise MetricsError(
                f"fid requires at least 2 images in {label}_path to estimate a "
                f"covariance (found {n} in {path!r})."
            )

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

    # Dispatch table closes over this call's inputs/params and resolves each
    # registered metric via the shared registry. ``ape_mean`` is not a directly
    # registered scalar metric -- it post-reduces ``ape`` (which returns a
    # per-frame array) -- so it stays a bespoke closure here.
    reg = PRODUCTION_METRICS
    dispatch = {
        "mpjpe": lambda: reg["mpjpe"](predictions, references, joint_weights=joint_weights),
        "pa_mpjpe": lambda: reg["pa_mpjpe"](predictions, references, joint_weights=joint_weights),
        "pck": lambda: reg["pck"](
            predictions, references, threshold=pck_threshold, joint_weights=joint_weights
        ),
        "dtw_mje": lambda: reg["dtw_mje"](predictions, references, joint_weights=joint_weights),
        # nanmean so a single all-NaN (dropped) frame does not poison the scalar,
        # consistent with mpjpe's NaN handling. Guard T=0 (empty) to return NaN
        # instead of emitting a nanmean-of-empty RuntimeWarning.
        "ape_mean": lambda: _safe_ape_mean(ape(predictions, references)),
    }

    for m in metrics:
        if m in dispatch:
            results[m] = dispatch[m]()

    return results


# =============================================================================
# Internal Helpers
# =============================================================================


def _safe_ape_mean(per_frame: np.ndarray) -> float:
    """Mean of per-frame APE, NaN for empty / all-NaN input (no warnings)."""
    per_frame = np.asarray(per_frame, dtype=np.float64)
    if per_frame.size == 0 or np.all(np.isnan(per_frame)):
        return float("nan")
    return float(np.nanmean(per_frame))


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
        raise MetricsError("Expected (T, N, C) or (N, C) arrays")
    if predictions.shape != references.shape:
        raise MetricsError(f"Shape mismatch: {predictions.shape} vs {references.shape}")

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

    Uses a Sakoe-Chiba band for efficiency. The band half-width is
    ``max(max(T1, T2) // 4 + 1, abs(T1 - T2))``: the ``abs(T1 - T2)`` term is
    essential, since with only ``max(T1, T2) // 4 + 1`` the destination corner
    ``(T1 - 1, T2 - 1)`` becomes unreachable whenever the length difference
    exceeds the band (length ratios beyond ~1.4x), which forces the path through
    high-cost off-diagonal cells and over-estimates the distance. Including
    ``abs(T1 - T2)`` keeps that corner reachable. The path is optimal within the
    band only: where the best unconstrained warp leaves it, the cost is higher
    than full (unbanded) DTW (:func:`vlt.metrics.dtw.dtw_accumulate`).

    Args:
        cost: Cost matrix of shape (T1, T2)

    Returns:
        List of (i, j) index pairs along optimal path

    Raises:
        ValueError: If the optimal accumulated cost is non-finite, which would
            indicate the destination corner was never reached (a degenerate
            cost matrix or an over-restrictive band).
    """
    T1, T2 = cost.shape
    # Sakoe-Chiba band half-width. The abs(T1 - T2) term keeps the destination
    # corner reachable for skewed-length pairs (see docstring).
    band = max(max(T1, T2) // 4 + 1, abs(T1 - T2))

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

    if not np.isfinite(D[T1 - 1, T2 - 1]):
        raise MetricsError(
            "DTW failed to reach the destination cell (non-finite accumulated "
            "cost); the cost matrix may be degenerate or contain non-finite "
            "values."
        )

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
