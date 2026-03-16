"""Generic GPU-accelerated batched ROI cropping.

Provides reusable utilities for extracting image regions defined by landmarks
or bounding boxes.  Uses ``F.affine_grid`` / ``F.grid_sample`` for efficient
batched bilinear interpolation — the same approach used by the WiLoR and
TEASER extraction pipelines.

Example::

    from sltk.cropping import crop_roi_batched, landmarks_to_bboxes

    bboxes = landmarks_to_bboxes(my_landmarks[:, mouth_ids, :])
    crops = crop_roi_batched(images, bboxes, output_size=96, padding_scale=1.5)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def landmarks_to_bboxes(landmarks: torch.Tensor) -> torch.Tensor:
    """Compute axis-aligned bounding boxes from landmark subsets.

    Args:
        landmarks: ``(B, N, 2)`` pixel-coordinate landmarks.

    Returns:
        ``(B, 4)`` tensor of ``[x_min, y_min, x_max, y_max]``.
    """
    if landmarks.ndim != 3 or landmarks.shape[-1] != 2:
        raise ValueError(f"Expected (B, N, 2) landmarks, got {landmarks.shape}")

    mins, _ = landmarks.min(dim=1)  # (B, 2)
    maxs, _ = landmarks.max(dim=1)  # (B, 2)
    return torch.cat([mins, maxs], dim=1)  # (B, 4)


@torch.no_grad()
def crop_roi_batched(
    images: torch.Tensor,
    bboxes: torch.Tensor,
    output_size: int = 96,
    padding_scale: float = 1.5,
) -> torch.Tensor:
    """GPU-accelerated batched ROI crop via affine sampling.

    Extracts axis-aligned rectangular regions from *images*, expanding each
    bounding box by *padding_scale* around its centre, and resamples to a
    fixed ``(output_size, output_size)`` grid using bilinear interpolation.

    Args:
        images: ``(B, C, H, W)`` float32 tensor (pixel values in any range).
        bboxes: ``(B, 4)`` tensor of ``[x_min, y_min, x_max, y_max]`` in
            pixel coordinates.
        output_size: Side length of the square output crop.
        padding_scale: Multiplicative factor applied to the bbox size around
            its centre (1.0 = tight crop, 1.5 = 50 % padding).

    Returns:
        ``(B, C, output_size, output_size)`` cropped and resampled images.
    """
    B, C, H, W = images.shape
    if B == 0:
        return images.new_empty((0, C, output_size, output_size))

    device = images.device

    # Centre and half-size of each bbox
    cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0
    cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0
    half_w = (bboxes[:, 2] - bboxes[:, 0]) / 2.0 * padding_scale
    half_h = (bboxes[:, 3] - bboxes[:, 1]) / 2.0 * padding_scale

    # Make the crop square (take the larger side)
    half_size = torch.max(half_w, half_h)

    # Build (B, 2, 3) affine matrix mapping output [-1, 1] → source [-1, 1]
    # Source pixel range for each crop: [cx - half_size, cx + half_size]
    # Normalise to grid_sample's [-1, 1] coordinate space:
    #   x_src_norm = x_pixel * 2 / (W - 1) - 1
    sx = half_size / ((W - 1) / 2.0)
    sy = half_size / ((H - 1) / 2.0)
    tx = cx / ((W - 1) / 2.0) - 1.0
    ty = cy / ((H - 1) / 2.0) - 1.0

    theta = torch.zeros(B, 2, 3, device=device, dtype=images.dtype)
    theta[:, 0, 0] = sx
    theta[:, 1, 1] = sy
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    grid = F.affine_grid(
        theta,
        size=[B, C, output_size, output_size],
        align_corners=True,
    )
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
