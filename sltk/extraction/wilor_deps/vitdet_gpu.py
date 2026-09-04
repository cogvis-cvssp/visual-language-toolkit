"""
GPU-Accelerated ViTDet Batch Processor for WiLoR Hand Pose Estimation

Optimized for NVIDIA H200 GPU with 141GB HBM3 memory.

Key Optimizations:
    1. Full GPU pipeline - no CPU-GPU transfers during processing
    2. Batched grid_sample for efficient affine crops
    3. ROI-based Gaussian blur (not full image)
    4. Vectorized operations throughout
    5. Pre-allocated output buffers
    6. Memory-efficient chunked processing for large batches

Author: Optimized for sign language video processing pipeline
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ViTDetConfig:
    """Configuration for ViTDet batch processor."""

    img_size: int = 256
    bbox_shape: tuple[int, int] | None = None
    image_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    rescale_factor: float = 2.5

    @classmethod
    def from_cfg(cls, cfg) -> "ViTDetConfig":
        """Create config from yacs CfgNode."""
        return cls(
            img_size=cfg.MODEL.IMAGE_SIZE,
            bbox_shape=cfg.MODEL.get("BBOX_SHAPE", None),
            image_mean=tuple(cfg.MODEL.IMAGE_MEAN),
            image_std=tuple(cfg.MODEL.IMAGE_STD),
        )


class ViTDetGPUProcessor:
    """
    GPU-accelerated batch processor for hand detection crops.

    Replaces ViTDetDataset/ViTDetDatasetBatch with a fully GPU-based pipeline.
    Designed for maximum throughput on H200 GPUs.

    Features:
        - Batched affine transforms via grid_sample
        - Efficient Gaussian blur using separable convolution
        - Vectorized normalization
        - Zero CPU-GPU transfers during processing
        - Support for variable detection counts per frame

    Example:
        >>> processor = ViTDetGPUProcessor(config, device)
        >>> batch = processor(frames, boxes, is_right, img_indices, confidences)
        >>> # batch['img'] is ready for WiLoR model input
    """

    def __init__(
        self,
        config: ViTDetConfig,
        device: torch.device,
        max_kernel_size: int = 31,
    ):
        """
        Initialize the GPU processor.

        Args:
            config: ViTDetConfig with model parameters
            device: Target CUDA device
            max_kernel_size: Maximum Gaussian kernel size to pre-compute
        """
        self.config = config
        self.device = device
        self.img_size = config.img_size
        self.bbox_shape = config.bbox_shape

        # Pre-compute normalization tensors on GPU
        # Shape: (1, 3, 1, 1) for broadcasting over (N, C, H, W)
        self.mean = (
            torch.tensor(config.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            * 255.0
        )

        self.std = (
            torch.tensor(config.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            * 255.0
        )

        # Pre-compute Gaussian kernels for common sigma values
        # This avoids kernel computation during inference
        self._precompute_gaussian_kernels(max_kernel_size)

    def _precompute_gaussian_kernels(self, max_size: int):
        """
        Pre-compute 1D Gaussian kernels for separable convolution.

        Separable 2D Gaussian = 1D horizontal * 1D vertical
        This is O(2n) vs O(n²) for direct 2D convolution.
        """
        self.gaussian_kernels = {}

        for ksize in range(3, max_size + 1, 2):  # Odd kernel sizes only
            sigma = (ksize - 1) / 6.0  # Approximate sigma from kernel size

            # 1D Gaussian kernel
            x = torch.arange(ksize, device=self.device, dtype=torch.float32)
            x = x - (ksize - 1) / 2
            kernel_1d = torch.exp(-(x**2) / (2 * sigma**2))
            kernel_1d = kernel_1d / kernel_1d.sum()

            # Store as (1, 1, 1, ksize) for F.conv2d
            self.gaussian_kernels[ksize] = kernel_1d.view(1, 1, 1, ksize)

    def _get_gaussian_kernel(self, sigma: float) -> tuple[torch.Tensor, int]:
        """
        Get pre-computed Gaussian kernel for given sigma.

        Args:
            sigma: Standard deviation of Gaussian

        Returns:
            Tuple of (1D kernel tensor, kernel size)
        """
        # Compute kernel size from sigma (covers 99.7% of distribution)
        ksize = int(np.ceil(sigma * 6)) | 1  # Ensure odd
        ksize = max(3, min(ksize, max(self.gaussian_kernels.keys())))

        if ksize not in self.gaussian_kernels:
            # Fallback: compute on-the-fly (rare case)
            x = torch.arange(ksize, device=self.device, dtype=torch.float32)
            x = x - (ksize - 1) / 2
            kernel_1d = torch.exp(-(x**2) / (2 * sigma**2))
            kernel_1d = kernel_1d / kernel_1d.sum()
            return kernel_1d.view(1, 1, 1, ksize), ksize

        return self.gaussian_kernels[ksize], ksize

    @torch.no_grad()
    def _apply_gaussian_blur_batched(
        self,
        images: torch.Tensor,
        sigma: float,
    ) -> torch.Tensor:
        """
        Apply Gaussian blur using separable convolution.

        This is more efficient than 2D convolution:
        - 2D conv: O(N * C * H * W * K²)
        - Separable: O(N * C * H * W * 2K)

        Args:
            images: (N, C, H, W) tensor
            sigma: Gaussian standard deviation

        Returns:
            Blurred images (N, C, H, W)
        """
        if sigma < 0.55:
            return images

        kernel_1d, ksize = self._get_gaussian_kernel(sigma)
        pad = ksize // 2

        N, C, H, W = images.shape

        # Reshape for grouped convolution: (N*C, 1, H, W)
        # Use reshape instead of view to handle non-contiguous tensors
        x = images.reshape(N * C, 1, H, W)

        # Horizontal pass
        x = F.pad(x, (pad, pad, 0, 0), mode="reflect")
        x = F.conv2d(x, kernel_1d, groups=1)

        # Vertical pass (transpose kernel)
        x = F.pad(x, (0, 0, pad, pad), mode="reflect")
        x = F.conv2d(x, kernel_1d.transpose(2, 3), groups=1)

        return x.reshape(N, C, H, W)

    @torch.no_grad()
    def _compute_bbox_geometry(
        self,
        boxes: torch.Tensor,
        rescale_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute centers and sizes from bounding boxes.

        Vectorized computation for all detections simultaneously.

        Args:
            boxes: (M, 4) tensor of [x1, y1, x2, y2]
            rescale_factor: Scale factor for bbox expansion

        Returns:
            centers: (M, 2) tensor of [cx, cy]
            bbox_sizes: (M,) tensor of bbox sizes
        """
        # Compute centers: midpoint of bbox
        centers = (boxes[:, 2:4] + boxes[:, 0:2]) / 2.0

        # Compute scales (normalized by 200 as per original WiLoR convention)
        scales = rescale_factor * (boxes[:, 2:4] - boxes[:, 0:2]) / 200.0

        # Apply aspect ratio expansion if configured
        if self.bbox_shape is not None:
            target_ratio = self.bbox_shape[0] / self.bbox_shape[1]
            scales_200 = scales * 200

            current_ratio = scales_200[:, 0] / (scales_200[:, 1] + 1e-8)

            # Expand width or height to match target aspect ratio
            needs_width_expand = current_ratio < target_ratio

            # Clone to avoid in-place modification issues
            scales_200 = scales_200.clone()
            scales_200[needs_width_expand, 0] = scales_200[needs_width_expand, 1] * target_ratio
            scales_200[~needs_width_expand, 1] = scales_200[~needs_width_expand, 0] / target_ratio

            bbox_sizes = scales_200.max(dim=1).values
        else:
            bbox_sizes = (scales * 200).max(dim=1).values

        return centers, bbox_sizes

    @torch.no_grad()
    def _build_affine_grids(
        self,
        centers: torch.Tensor,
        bbox_sizes: torch.Tensor,
        is_right: torch.Tensor,
        img_h: int,
        img_w: int,
    ) -> torch.Tensor:
        """
        Build affine sampling grids for all detections.

        Uses F.affine_grid to create sampling coordinates that:
        1. Center the crop on the detection
        2. Scale to the target patch size
        3. Flip horizontally for left hands

        Args:
            centers: (M, 2) detection centers [cx, cy]
            bbox_sizes: (M,) bounding box sizes
            is_right: (M,) 1.0 for right hand, 0.0 for left
            img_h, img_w: Source image dimensions

        Returns:
            Sampling grid (M, img_size, img_size, 2) in [-1, 1] coordinates
        """
        M = centers.shape[0]

        # Build 2x3 affine matrices
        # grid_sample expects: x_src = theta[0,0]*x_dst + theta[0,1]*y_dst + theta[0,2]
        #                      y_src = theta[1,0]*x_dst + theta[1,1]*y_dst + theta[1,2]

        theta = torch.zeros(M, 2, 3, device=self.device, dtype=torch.float32)

        # Scale factors: map [-1,1] grid to bbox region in normalized image coords
        # bbox_size in pixels -> fraction of image
        sx = bbox_sizes / img_w
        sy = bbox_sizes / img_h

        # Translation: center of bbox in normalized [-1, 1] coordinates
        tx = (centers[:, 0] / img_w) * 2 - 1
        ty = (centers[:, 1] / img_h) * 2 - 1

        # Flip sign for left hands (is_right=0 -> flip_sign=-1)
        # Only flip the scale to mirror content, NOT the translation.
        # The crop should still be centered on the bbox, just with mirrored content.
        flip_sign = 2 * is_right - 1

        # Affine matrix components
        theta[:, 0, 0] = sx * flip_sign  # Scale X with flip (mirrors content for left hands)
        theta[:, 1, 1] = sy  # Scale Y
        theta[:, 0, 2] = tx  # Translate X (NOT flipped - crop stays at bbox center)
        theta[:, 1, 2] = ty  # Translate Y

        # Generate sampling grid
        grid = F.affine_grid(
            theta,
            size=(M, 1, self.img_size, self.img_size),
            align_corners=False,
        )

        return grid

    @torch.no_grad()
    def __call__(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        is_right: torch.Tensor,
        img_indices: torch.Tensor,
        confidences: torch.Tensor,
        rescale_factor: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Extract and preprocess hand crops for WiLoR model.

        Full GPU pipeline with no CPU transfers.

        Args:
            images: (N, H, W, 3) uint8 tensor - batch of video frames on GPU
            boxes: (M, 4) float32 tensor - bounding boxes [x1, y1, x2, y2]
            is_right: (M,) float32 tensor - 1.0 for right hand, 0.0 for left
            img_indices: (M,) int32/int64 tensor - source frame index for each detection
            confidences: (M,) float32 tensor - YOLO detection confidence scores
            rescale_factor: Optional override for bbox expansion factor

        Returns:
            Dictionary with preprocessed batch ready for WiLoR:
                - img: (M, 3, img_size, img_size) normalized patches
                - box_center: (M, 2) detection centers
                - box_size: (M,) bbox sizes
                - right: (M,) handedness flags
                - img_idx: (M,) source frame indices
                - img_size: (M, 2) source image dimensions [W, H]
                - confidence: (M,) detection confidences
        """
        if rescale_factor is None:
            rescale_factor = self.config.rescale_factor

        M = boxes.shape[0]

        # Handle empty detection case
        if M == 0:
            return self._create_empty_batch(images.shape[1], images.shape[2])

        # Ensure all inputs are on correct device
        boxes = boxes.to(self.device, dtype=torch.float32)
        is_right = is_right.to(self.device, dtype=torch.float32)
        img_indices = img_indices.to(self.device, dtype=torch.int64)
        confidences = confidences.to(self.device, dtype=torch.float32)

        # Get image dimensions
        N, H, W, C = images.shape

        # Compute bbox geometry (vectorized)
        centers, bbox_sizes = self._compute_bbox_geometry(boxes, rescale_factor)

        # Compute antialiasing blur sigma
        # Based on downsampling factor (original image -> patch size)
        downsample_factors = bbox_sizes / self.img_size
        max_downsample = downsample_factors.max().item() / 2.0  # Match official WiLoR
        sigma = max(0, (max_downsample - 1) / 2)

        # Gather the source frame for each detection *before* converting to
        # float32, so only the (M, H, W, 3) gathered frames are ever held in
        # float32 — never all N frames at once. Materialising every frame in
        # float32 costs ~12.7 GiB for 128 4K frames and is pure waste when only
        # a handful are actually indexed. Convert (M, H, W, 3) -> (M, 3, H, W).
        src_images = images[img_indices].permute(0, 3, 1, 2).to(dtype=torch.float32)

        # Apply Gaussian blur for antialiasing if needed. Applying it to the
        # gathered per-detection frames is equivalent to blurring the source
        # frames first (same pixels, same kernel) but bounded by M, not N.
        if sigma > 0.55:
            src_images = self._apply_gaussian_blur_batched(src_images, sigma)

        # Build affine sampling grids for all detections
        grids = self._build_affine_grids(centers, bbox_sizes, is_right, H, W)

        # Extract patches via grid_sample (batched bilinear interpolation)
        patches = F.grid_sample(
            src_images,
            grids,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        # Apply normalization: (patch - mean) / std
        patches = (patches - self.mean) / self.std

        # Build output dictionary matching original ViTDetDataset format
        return {
            "img": patches,  # (M, 3, H, W)
            "box_center": centers,  # (M, 2)
            "box_size": bbox_sizes,  # (M,)
            "right": is_right,  # (M,)
            "img_idx": img_indices,  # (M,)
            "img_size": torch.tensor(  # (M, 2)
                [[W, H]], device=self.device, dtype=torch.float32
            ).expand(M, 2),
            "confidence": confidences,  # (M,)
        }

    def _create_empty_batch(self, img_h: int, img_w: int) -> dict[str, torch.Tensor]:
        """Create empty batch structure for zero-detection case."""
        return {
            "img": torch.empty(
                (0, 3, self.img_size, self.img_size), device=self.device, dtype=torch.float32
            ),
            "box_center": torch.empty((0, 2), device=self.device, dtype=torch.float32),
            "box_size": torch.empty((0,), device=self.device, dtype=torch.float32),
            "right": torch.empty((0,), device=self.device, dtype=torch.float32),
            "img_idx": torch.empty((0,), device=self.device, dtype=torch.int64),
            "img_size": torch.empty((0, 2), device=self.device, dtype=torch.float32),
            "confidence": torch.empty((0,), device=self.device, dtype=torch.float32),
        }


class ViTDetGPUProcessorChunked(ViTDetGPUProcessor):
    """
    Memory-efficient chunked processor for very large detection batches.

    Processes detections in chunks to avoid OOM on extremely dense frames.
    Inherits all optimizations from ViTDetGPUProcessor.

    Use this when processing frames with potentially hundreds of detections.
    """

    def __init__(
        self,
        config: ViTDetConfig,
        device: torch.device,
        chunk_size: int = 512,
        **kwargs,
    ):
        """
        Initialize chunked processor.

        Args:
            config: ViTDetConfig with model parameters
            device: Target CUDA device
            chunk_size: Maximum detections to process per chunk
        """
        super().__init__(config, device, **kwargs)
        self.chunk_size = chunk_size

    @torch.no_grad()
    def __call__(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        is_right: torch.Tensor,
        img_indices: torch.Tensor,
        confidences: torch.Tensor,
        rescale_factor: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Process detections in memory-efficient chunks.

        Same interface as parent class, but processes in chunks internally.
        """
        M = boxes.shape[0]

        # For small batches, use parent implementation directly
        if M <= self.chunk_size:
            return super().__call__(
                images, boxes, is_right, img_indices, confidences, rescale_factor
            )

        # Process in chunks and concatenate
        all_outputs = []

        for start in range(0, M, self.chunk_size):
            end = min(start + self.chunk_size, M)

            chunk_output = super().__call__(
                images,
                boxes[start:end],
                is_right[start:end],
                img_indices[start:end],
                confidences[start:end],
                rescale_factor,
            )
            all_outputs.append(chunk_output)

        # Concatenate all chunks
        return {
            key: torch.cat([out[key] for out in all_outputs], dim=0)
            for key in all_outputs[0].keys()
        }
