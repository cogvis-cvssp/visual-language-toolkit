"""
SignRep inference pipeline for dictionary extraction, continuous features,
and gloss spotting.

Ported from SignRepID into VLT's module structure. Provides three modes:
  1. dictionary  -- isolated sign video -> pooled 768-dim feature
  2. continuous   -- full video -> dense sliding-window features
  3. spot         -- match segments against dictionary features

Split into a :class:`SignRepVideoEmbedder` (the model + extraction) and a
:class:`SignRepSpotter` (dictionary build + matching, consuming any embedder).
Use the registry accessors rather than constructing directly:

    from sltk.embedding import get_spotter

    spotter = get_spotter("signrep")
    result = spotter.extract_dictionary("sign.mp4", method="middle")
    result = spotter.spot_from_video("video.mp4", "segments.json", ["dict/"], top_k=20)
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch.transforms import ToTensorV2
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from sltk.embedding.base import BaseSpotter, BaseVideoEmbedder, SpotterConfig
from sltk.embedding.signrep import SignRepConfig
from sltk.embedding.spotting_core import (
    FEATURE_DIM,
    POOLING_METHODS,
    SEGMENT_LENGTH,
    SEGMENT_POOLING,
    VIDEO_EXTENSIONS,
    ContinuousResult,
    DictionaryIndex,
    DictionaryResult,
    SegmentMatch,
    SpottingResult,
    find_overlapping_windows,
    frame_to_ms,
    load_segments,
    parse_gloss_name,
    segments_for_video,
)
from sltk.exceptions import ValidationError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (SEGMENT_LENGTH / FEATURE_DIM / VIDEO_EXTENSIONS come from spotting_core)
# ---------------------------------------------------------------------------

MODEL_PARAMS = {
    "ckpt_dir": None,
    "backbone_params": {"drop_path_rate": 0.0, "num_cls_tokens": 0},
    "out_dim": FEATURE_DIM,
    "mask_ratio": 0.0,
    "init_weights": False,
    "cls_head_params": {
        "latents_params": {"hidden_dim": 512, "out_dim": 384},
        "total_frames": SEGMENT_LENGTH,
        "projection_params": {
            "full_body_angles": {"hidden_dim": None, "output_dim": 22 * 2},
            "full_right_angles": {"hidden_dim": None, "output_dim": 41 * 2},
            "full_left_angles": {"hidden_dim": None, "output_dim": 41 * 2},
            "body_pose": {"hidden_dim": None, "output_dim": 61 * 3},
            "right_pose": {"hidden_dim": None, "output_dim": 21 * 3},
            "left_pose": {"hidden_dim": None, "output_dim": 21 * 3},
            "body_dist": {"hidden_dim": None, "output_dim": 12 * 22 * 3},
            "right_dist": {"hidden_dim": None, "output_dim": 5 * 11 * 3},
            "left_dist": {"hidden_dim": None, "output_dim": 5 * 11 * 3},
        },
    },
}


# ---------------------------------------------------------------------------
# Frame transform
# ---------------------------------------------------------------------------


class FrameTransform:
    """Per-frame resize + ImageNet normalization."""

    def __init__(self):
        self.transform = A.Compose(
            [
                A.Resize(224, 224, p=1.0),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                    max_pixel_value=255.0,
                    p=1.0,
                ),
                ToTensorV2(p=1.0),
            ]
        )

    def __call__(self, frame):
        return self.transform(image=frame)["image"]


# ---------------------------------------------------------------------------
# Video segment datasets
# ---------------------------------------------------------------------------


class VideoSegmentDataset(Dataset):
    """Yields (C, T, H, W) segments via frame seeking. Memory-efficient."""

    def __init__(
        self,
        video_path,
        stride,
        segment_length=SEGMENT_LENGTH,
        transform=None,
        pad_short=True,
    ):
        self.video_path = str(video_path)
        self.stride = stride
        self.segment_length = segment_length
        self.transform = transform or FrameTransform()
        self.pad_short = pad_short

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

        self.start_indices = self._compute_start_indices()

    def _compute_start_indices(self):
        if self.total_frames >= self.segment_length:
            indices = list(range(0, self.total_frames - self.segment_length + 1, self.stride))
            last_valid = self.total_frames - self.segment_length
            if indices and indices[-1] != last_valid:
                indices.append(last_valid)
            return indices
        elif self.pad_short and self.total_frames > 0:
            return [0]
        return []

    def __len__(self):
        return len(self.start_indices)

    def __getitem__(self, idx):
        start = self.start_indices[idx]
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        frames = []
        for _ in range(self.segment_length):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()

        if len(frames) == 0:
            raise RuntimeError(f"No frames read from {self.video_path} at pos {start}")

        while len(frames) < self.segment_length:
            frames.append(frames[-1].clone())

        segment = torch.stack(frames).permute(1, 0, 2, 3)  # (C, T, H, W)
        return segment, start


class SegmentCropDataset(Dataset):
    """Reads the middle SEGMENT_LENGTH frames of each provided segment.

    For segments shorter than SEGMENT_LENGTH, pads by repeating the last frame.
    For segments longer, takes the centered SEGMENT_LENGTH window.
    """

    def __init__(self, video_path, segments, segment_length=SEGMENT_LENGTH, transform=None):
        self.video_path = str(video_path)
        self.segment_length = segment_length
        self.transform = transform or FrameTransform()
        self.segments = segments

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.release()

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        seg = self.segments[idx]
        seg_start = seg["start_frame"]
        seg_end = seg["end_frame"]
        seg_len = seg_end - seg_start + 1

        # Always center a full segment_length window on the segment midpoint,
        # even when the segment is shorter than segment_length.
        mid = seg_start + seg_len // 2
        start = mid - self.segment_length // 2
        # Clamp to video bounds
        start = max(0, min(start, self.total_frames - self.segment_length))

        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        frames = []
        for _ in range(self.segment_length):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()

        if len(frames) == 0:
            raise RuntimeError(
                f"No frames read from {self.video_path} at pos {start} for segment {idx}"
            )

        # Pad to SEGMENT_LENGTH by repeating last frame
        while len(frames) < self.segment_length:
            frames.append(frames[-1].clone())

        segment = torch.stack(frames).permute(1, 0, 2, 3)  # (C, T, H, W)
        return segment, idx


class PreloadedVideoSegmentDataset(Dataset):
    """Preloads all frames then yields segments. Reliable seeking."""

    def __init__(
        self,
        video_path,
        stride,
        segment_length=SEGMENT_LENGTH,
        transform=None,
        pad_short=True,
    ):
        self.segment_length = segment_length
        self.transform = transform or FrameTransform()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        self.frames = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            self.frames.append(self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()

        self.total_frames = len(self.frames)
        if self.total_frames == 0:
            raise RuntimeError(f"No frames read from {video_path}")

        while len(self.frames) < segment_length and pad_short:
            self.frames.append(self.frames[-1].clone())

        effective_len = len(self.frames)
        if effective_len >= segment_length:
            self.start_indices = list(range(0, effective_len - segment_length + 1, stride))
            last_valid = effective_len - segment_length
            if self.start_indices and self.start_indices[-1] != last_valid:
                self.start_indices.append(last_valid)
        else:
            self.start_indices = []

    def __len__(self):
        return len(self.start_indices)

    def __getitem__(self, idx):
        start = self.start_indices[idx]
        segment = torch.stack(self.frames[start : start + self.segment_length])
        segment = segment.permute(1, 0, 2, 3)
        return segment, start


# ---------------------------------------------------------------------------
# Dictionary pooling strategies
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _remap_classifier_checkpoint(state_dict):
    """Remap classifier checkpoint keys to FINAL model structure."""
    remapped = {}
    skipped = []
    for k, v in state_dict.items():
        if k.startswith("backbone.backbone."):
            remapped[k[len("backbone.") :]] = v
        elif k.startswith("backbone."):
            remapped[k[len("backbone.") :]] = v
        else:
            skipped.append(k)
    if skipped:
        logger.info("Skipped %d classifier-specific keys", len(skipped))
    return remapped


def load_model(checkpoint_path, device):
    """Load model with auto-detected checkpoint format."""
    from sltk.embedding.signrep_models.final_model import Model

    logger.info("Initializing SignRep model...")
    model = Model(**MODEL_PARAMS)

    logger.info("Loading checkpoint: %s", checkpoint_path)
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        # weights_only=False unpickles arbitrary objects, which executes any code
        # embedded in a crafted checkpoint (RCE). Only load SignRep checkpoints
        # from a trusted source. Security-conscious deployments can force the safe
        # path with SLTK_STRICT_CHECKPOINT_LOADING=1 (no unsafe fallback).
        if os.environ.get("SLTK_STRICT_CHECKPOINT_LOADING") == "1":
            raise RuntimeError(
                f"Safe checkpoint load (weights_only=True) failed for {checkpoint_path}: "
                f"{exc}. Unset SLTK_STRICT_CHECKPOINT_LOADING to allow the unsafe "
                "full-unpickle fallback for trusted checkpoints."
            ) from exc
        logger.warning(
            "weights_only=True failed for %s (%s); retrying with weights_only=False "
            "(unsafe full unpickle -- only do this for trusted checkpoints).",
            checkpoint_path,
            exc,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
        fmt = "dict with 'model' key"
    elif isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
        fmt = "dict with 'model_state' key"
    else:
        state_dict = checkpoint
        fmt = "flat state dict"

    sample_keys = list(state_dict.keys())[:5]
    is_classifier_ckpt = any(k.startswith("backbone.backbone.") for k in sample_keys)

    if is_classifier_ckpt:
        logger.info("Checkpoint format: %s (classifier model -- remapping keys)", fmt)
        state_dict = _remap_classifier_checkpoint(state_dict)
        has_trained_heads = any(
            k.startswith(("fc.", "active_head.", "cls_head.")) for k in state_dict
        )
    else:
        logger.info("Checkpoint format: %s", fmt)
        has_trained_heads = any(k.startswith(("fc.", "active_head.")) for k in state_dict)

    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys:
        logger.info(
            "Missing keys (%d): %s...",
            len(result.missing_keys),
            result.missing_keys[:5],
        )
    if result.unexpected_keys:
        logger.info(
            "Unexpected keys (%d): %s...",
            len(result.unexpected_keys),
            result.unexpected_keys[:5],
        )

    if not has_trained_heads:
        # The activity head is untrained, so its softmax outputs would be
        # meaningless. We skip running it entirely (need_active is gated on this
        # flag downstream) and persist active_probs as zeros. Activity-weighted
        # pooling is unavailable; use a window-position method ("middle") instead.
        logger.warning(
            "Trained activity head not found. Activity probabilities are unavailable "
            "and will be saved as zeros; activity-weighted pooling is disabled "
            "(use method='middle' for dictionary extraction)."
        )

    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Parameters: %s", f"{param_count:,}")

    model = model.to(device)
    model.eval()
    model._has_trained_heads = has_trained_heads
    logger.info("Model ready on %s", device)
    return model


# ---------------------------------------------------------------------------
# Embedder backend
# ---------------------------------------------------------------------------


class SignRepVideoEmbedder(BaseVideoEmbedder):
    """SignRep video embedder: owns the model and all video -> feature extraction."""

    name = "signrep"

    def __init__(self, config: SignRepConfig | None = None):
        self.config = config or SignRepConfig()
        self.model: Any = None
        self._device: Any = None
        self.amp = False
        self.active_index = 1
        self._transform: Any = None

    # -- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if self.model is not None:
            return
        from sltk.utils.device import resolve_device

        device = resolve_device(self.config.device)
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device = "cpu"
        self._device = torch.device(device)
        self.amp = self.config.amp and (device not in ("cpu", "mps"))

        checkpoint = self.config.checkpoint_path
        if checkpoint is None:
            from sltk.extraction.weights import get_weight_path

            checkpoint = get_weight_path("signrep_checkpoint")
            if checkpoint is None:
                raise FileNotFoundError(
                    "SignRep checkpoint not found. Place ckpt.pt at "
                    "sltk/weights/signrep/ckpt.pt or set SLTK_SIGNREP_CHECKPOINT."
                )
        self.model = load_model(str(checkpoint), self._device)

    def is_loaded(self) -> bool:
        return self.model is not None

    def close(self) -> None:
        self.model = None

    # -- properties ---------------------------------------------------------
    @property
    def embedding_dim(self) -> int:
        return self.config.out_dim

    @property
    def device(self) -> Any:
        self.load()
        return self._device

    @property
    def segment_length(self) -> int:
        return SEGMENT_LENGTH

    @property
    def supports_active_probs(self) -> bool:
        self.load()
        return bool(getattr(self.model, "_has_trained_heads", False))

    # -- windowed contract (consumed by the spotter) ------------------------
    def embed_windows(self, video_path, stride, need_active=True):
        """Core batched extraction. Returns GPU tensors (or None if no windows)."""
        self.load()
        DatasetClass = PreloadedVideoSegmentDataset if self.config.preload else VideoSegmentDataset
        dataset = DatasetClass(video_path=str(video_path), stride=stride)

        if len(dataset) == 0:
            return None

        effective_workers = 0 if self.config.preload else self.config.num_workers
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=effective_workers,
            pin_memory=(str(self._device) != "cpu"),
            drop_last=False,
            persistent_workers=effective_workers > 0,
        )

        all_features = []
        all_active_probs = []
        all_frame_indices = []

        with torch.inference_mode():
            for batch_segments, batch_starts in dataloader:
                batch_segments = batch_segments.to(self._device, non_blocking=True)

                if self.amp:
                    with torch.amp.autocast(self._device.type):
                        outputs = self.model.inference_forward(
                            batch_segments, need_active=need_active
                        )
                else:
                    outputs = self.model.inference_forward(batch_segments, need_active=need_active)

                all_features.append(outputs["latent"])
                if need_active and "cls_active" in outputs:
                    probs = torch.softmax(outputs["cls_active"], dim=-1)[:, self.active_index]
                    all_active_probs.append(probs)
                all_frame_indices.append(batch_starts)

        features = torch.cat(all_features, dim=0).float()  # ensure fp32 after AMP
        frame_indices = torch.cat(all_frame_indices, dim=0)
        active_probs = torch.cat(all_active_probs, dim=0).float() if all_active_probs else None

        return features, active_probs, frame_indices, dataset.fps, dataset.total_frames

    def embed_segment_crops(self, video_path, segments):
        """Embed the centered crop of each segment. Returns (features, seg_indices, fps)."""
        self.load()
        dataset = SegmentCropDataset(
            video_path=str(video_path),
            segments=segments,
            segment_length=SEGMENT_LENGTH,
        )
        fps = dataset.fps

        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(str(self._device) != "cpu"),
            drop_last=False,
        )

        all_features = []
        all_seg_indices = []
        with torch.inference_mode():
            for batch_segments, batch_indices in dataloader:
                batch_segments = batch_segments.to(self._device, non_blocking=True)
                if self.amp:
                    with torch.amp.autocast(self._device.type):
                        outputs = self.model.inference_forward(batch_segments, need_active=False)
                else:
                    outputs = self.model.inference_forward(batch_segments, need_active=False)
                all_features.append(outputs["latent"])
                all_seg_indices.append(batch_indices)

        features = torch.cat(all_features, dim=0).float()
        seg_indices = torch.cat(all_seg_indices, dim=0)
        return features, seg_indices, fps

    # -- duck-typed contract (consumed by SimilaritySearch) -----------------
    def embed_video(self, video_path, aggregation="mean", return_all_segments=False):
        """Embed a clip into one pooled, L2-normalized vector."""
        from sltk.embedding.signrep import _resolve_aggregation

        method = _resolve_aggregation(aggregation)
        result = self.embed_windows(
            video_path, self.config.stride, need_active=self.supports_active_probs
        )
        if result is None:
            raise RuntimeError(f"No valid segments in {video_path}")
        features_gpu, active_probs_gpu, _frame_indices, _fps, _total = result
        pooled = POOLING_METHODS[method](features_gpu, active_probs=active_probs_gpu)
        pooled = F.normalize(pooled.unsqueeze(0), dim=1).squeeze(0)
        feature = pooled.cpu().numpy()
        if return_all_segments:
            all_f = features_gpu.cpu().numpy()
            return {
                "embedding": feature,
                "segments": all_f,
                "latents": all_f,
                "num_segments": len(all_f),
            }
        return feature

    def embed_frames(self, frames, aggregation="mean", return_all_segments=False):
        """Embed an in-memory ``(T, H, W, C)`` RGB frame array."""
        from sltk.embedding.signrep import _resolve_aggregation

        method = _resolve_aggregation(aggregation)
        self.load()
        if self._transform is None:
            self._transform = FrameTransform()

        transformed = torch.stack([self._transform(f) for f in frames])  # (T, C, H, W)

        segment_features = []
        stride = self.config.stride
        with torch.inference_mode():
            for i in range(0, transformed.shape[0], stride):
                segment = transformed[i : i + SEGMENT_LENGTH]
                if segment.shape[0] < SEGMENT_LENGTH:
                    continue
                segment = segment.unsqueeze(0).permute(0, 2, 1, 3, 4).to(self._device)
                if self.amp:
                    with torch.amp.autocast(self._device.type):
                        output = self.model.inference_forward(segment)
                else:
                    output = self.model.inference_forward(segment)
                segment_features.append(output["latent"][0].cpu().numpy())

        if not segment_features:
            raise ValidationError("Video too short to extract any segments")

        features_array = np.array(segment_features)
        # Dispatch on the *resolved* pooling method (not the raw aggregation
        # string) so this in-process numpy path stays consistent with
        # embed_video's POOLING_METHODS lookup.
        embedding = (
            features_array.mean(axis=0) if method == "mean_pool" else features_array.max(axis=0)
        )
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        if return_all_segments:
            return {
                "embedding": embedding,
                "segments": features_array,
                "latents": features_array,
                "num_segments": len(segment_features),
            }
        return embedding


# ---------------------------------------------------------------------------
# Spotter backend
# ---------------------------------------------------------------------------


class SignRepSpotter(BaseSpotter):
    """SignRep gloss spotter: dictionary build + cosine matching over an embedder.

    Example:
        from sltk.embedding import get_spotter
        spotter = get_spotter("signrep")
        result = spotter.extract_dictionary("sign.mp4", method="middle")
        result = spotter.spot_from_video("video.mp4", "segments.json", ["dict/"])
    """

    def __init__(
        self, embedder: BaseVideoEmbedder | None = None, config: SpotterConfig | None = None
    ):
        super().__init__(embedder or SignRepVideoEmbedder(), config)
        # Embedded dictionary-video directories, so a repeat load_dictionary in one
        # process does not re-embed them. Keyed by the videos' paths, sizes and mtimes.
        self._video_dictionary_cache: dict[tuple, tuple] = {}

    @property
    def name(self) -> str:
        return "signrep"

    # ----- Mode 1: dictionary -----

    def extract_dictionary(
        self,
        video_path: str | Path,
        method: str = "middle",
        stride: int = 1,
    ) -> DictionaryResult:
        """Extract a representative feature from an isolated sign video.

        Args:
            video_path: Path to video file.
            method: Pooling strategy. One of: middle, max_pool, mean_pool.
            stride: Frame stride between windows.

        Returns:
            DictionaryResult with the pooled feature and metadata.
        """
        # Only request activity probs when the model has a trained activity head;
        # otherwise the head holds untrained weights and its probs are meaningless.
        need_active = self.embedder.supports_active_probs
        result = self.embedder.embed_windows(video_path, stride, need_active=need_active)
        if result is None:
            raise RuntimeError(f"No valid segments in {video_path}")

        features_gpu, active_probs_gpu, frame_indices, fps, total_frames = result

        pool_fn = POOLING_METHODS.get(method)
        if pool_fn is None:
            raise ValidationError(
                f"Unknown pooling method '{method}'. "
                f"Choose from: {list(POOLING_METHODS.keys())}"
            )

        pooled = pool_fn(features_gpu, active_probs=active_probs_gpu)

        # L2-normalize after pooling
        pooled = F.normalize(pooled.unsqueeze(0), dim=1).squeeze(0)

        return DictionaryResult(
            feature=pooled.cpu().numpy(),
            all_features=features_gpu.cpu().numpy(),
            active_probs=(
                active_probs_gpu.cpu().numpy()
                if active_probs_gpu is not None
                else np.zeros(len(features_gpu))
            ),
            frame_indices=frame_indices.cpu().numpy(),
            fps=fps,
            total_frames=total_frames,
            pooling_method=method,
            source_path=str(video_path),
            segment_length=self.embedder.segment_length,
            embedder=self.embedder.name,
        )

    def extract_dictionary_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path | None = None,
        method: str = "middle",
        stride: int = 1,
        resume: bool = False,
    ) -> dict[str, DictionaryResult]:
        """Batch extract dictionary features from a directory of videos.

        Returns dict mapping filename_stem -> DictionaryResult.
        Optionally saves .npz files to output_dir.
        """
        input_dir = Path(input_dir)
        video_paths = sorted(
            p for p in input_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS and p.is_file()
        )
        logger.info("Found %d videos in %s", len(video_paths), input_dir)

        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        results = {}
        for video_path in tqdm(video_paths, desc="Dictionary extraction"):
            stem = video_path.stem

            if resume and output_dir is not None:
                out_path = output_dir / video_path.relative_to(input_dir).with_suffix(".npz")
                if out_path.exists():
                    continue

            try:
                result = self.extract_dictionary(video_path, method=method, stride=stride)
                results[stem] = result

                if output_dir is not None:
                    out_path = output_dir / video_path.relative_to(input_dir).with_suffix(".npz")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    result.save_npz(out_path)

            except Exception as e:
                logger.warning("Failed to extract %s: %s", video_path.name, e)

        logger.info("Processed %d videos", len(results))
        return results

    # ----- Mode 2: continuous -----

    def extract_continuous(
        self,
        video_path: str | Path,
        stride: int = 4,
    ) -> ContinuousResult:
        """Extract features from all sliding windows of a continuous video.

        Args:
            video_path: Path to video file.
            stride: Frame stride between windows (default: 4).

        Returns:
            ContinuousResult with L2-normalized features.
        """
        # Only request activity probs when the model has a trained activity head;
        # otherwise the head holds untrained weights and its probs are meaningless.
        need_active = self.embedder.supports_active_probs
        result = self.embedder.embed_windows(video_path, stride, need_active=need_active)
        if result is None:
            raise RuntimeError(f"No valid segments in {video_path}")

        features_gpu, active_probs_gpu, frame_indices, fps, total_frames = result

        # L2-normalize on GPU
        features_gpu = F.normalize(features_gpu, dim=1)

        return ContinuousResult(
            features=features_gpu.cpu().numpy(),
            active_probs=(
                active_probs_gpu.cpu().numpy()
                if active_probs_gpu is not None
                else np.zeros(len(features_gpu))
            ),
            frame_indices=frame_indices.cpu().numpy(),
            fps=fps,
            total_frames=total_frames,
            stride=stride,
            segment_length=self.embedder.segment_length,
            embedder=self.embedder.name,
        )

    # ----- Dictionary loading -----

    def load_dictionary(
        self,
        paths: Sequence[str | Path],
        feature_key: str = "best_latent",
        deduplicate: bool = True,
    ) -> DictionaryIndex:
        """Load dictionary features from .pt files, .npz directories, or a mix.

        Auto-detects format per path:
          - File ending in .pt  -> consolidated tensor (fast)
          - Directory            -> walks for .npz files (flexible); a directory
            with no .npz files but with videos is embedded in memory with
            :meth:`extract_dictionary`

        Multiple paths are merged into a single index.

        Args:
            paths: List of .pt file paths and/or directories of .npz files.
            feature_key: Key to read from .npz files (default: best_latent).
            deduplicate: If True, keep only one entry per unique gloss name
                (the first occurrence). Prevents duplicate matches in results.

        Returns:
            DictionaryIndex ready for spotting.
        """
        all_features = []
        glosses = []
        filenames = []
        source_dirs = []
        file_paths = []

        for path in paths:
            p = Path(path)

            if p.is_file() and p.suffix == ".pt":
                data = torch.load(p, map_location="cpu", weights_only=True)
                self._check_dictionary_model(data, p)
                feats = data["features"].float()
                names = data["filenames"]
                src = data.get("source_dir", p.stem)

                all_features.append(feats)
                for name in names:
                    filenames.append(name)
                    glosses.append(parse_gloss_name(name))
                    source_dirs.append(src)
                    file_paths.append(f"{src}/{name}.npz")

                logger.info("Loaded %s: %d entries (.pt)", p.name, feats.shape[0])

            elif p.is_dir():
                npz_files = sorted(p.rglob("*.npz"))
                if len(npz_files) == 0:
                    video_features = self._embed_dictionary_videos(p)
                    if video_features is None:
                        logger.warning("No .npz files or videos found in %s", p)
                        continue
                    feats, names, video_paths = video_features
                    all_features.append(feats)
                    for name, video_path in zip(names, video_paths):
                        filenames.append(name)
                        glosses.append(parse_gloss_name(name))
                        source_dirs.append(p.name)
                        file_paths.append(str(video_path))
                    continue

                dir_features = []
                for npz_path in tqdm(npz_files, desc=f"Loading dictionary ({p.name})"):
                    # allow_pickle defaults to False: these .npz files hold only
                    # plain ndarray data and may be shared between researchers, so
                    # object pickling must stay off (pickle in .npz is an RCE vector).
                    data = np.load(npz_path)
                    self._check_dictionary_model(data, npz_path)

                    feat = None
                    for key in [
                        feature_key,
                        "best_latent",
                        "best_feature",
                        "features",
                    ]:
                        if key in data:
                            feat = data[key].astype(np.float32)
                            break
                    if feat is None:
                        logger.warning("Skip %s: no feature key found", npz_path.name)
                        continue

                    if feat.ndim > 1:
                        feat = feat.mean(axis=0)

                    dir_features.append(feat)
                    filenames.append(npz_path.stem)
                    glosses.append(parse_gloss_name(npz_path.stem))
                    source_dirs.append(p.name)
                    file_paths.append(str(npz_path))

                if dir_features:
                    all_features.append(torch.from_numpy(np.stack(dir_features)).float())
                    logger.info("Loaded %s: %d entries (.npz)", p.name, len(dir_features))

            else:
                logger.warning("Skipping %s (not a .pt file or directory)", p)

        if len(all_features) == 0:
            raise FileNotFoundError(f"No valid dictionary entries in: {[str(p) for p in paths]}")

        features = torch.cat(all_features, dim=0)
        features = F.normalize(features, dim=1)

        total_before = len(glosses)

        if deduplicate:
            seen = {}
            keep = []
            for i, gloss in enumerate(glosses):
                if gloss not in seen:
                    seen[gloss] = i
                    keep.append(i)
            if len(keep) < total_before:
                keep_t = torch.tensor(keep, dtype=torch.long)
                features = features[keep_t]
                glosses = [glosses[i] for i in keep]
                filenames = [filenames[i] for i in keep]
                source_dirs = [source_dirs[i] for i in keep]
                file_paths = [file_paths[i] for i in keep]
                logger.info(
                    "Deduplicated: %d -> %d unique glosses",
                    total_before,
                    len(glosses),
                )

        logger.info(
            "Dictionary loaded: %d entries from %d source(s), %d-dim",
            len(glosses),
            len(paths),
            features.shape[1],
        )

        return DictionaryIndex(
            features=features.to(self.embedder.device),
            glosses=glosses,
            filenames=filenames,
            source_dirs=source_dirs,
            file_paths=file_paths,
        )

    def _embed_dictionary_videos(self, directory: Path):
        """Embed every video under ``directory``; ``None`` if it holds none."""
        video_paths = sorted(
            v for v in directory.rglob("*") if v.suffix.lower() in VIDEO_EXTENSIONS and v.is_file()
        )
        if not video_paths:
            return None
        signature = tuple((str(v), v.stat().st_size, v.stat().st_mtime_ns) for v in video_paths)
        cached = self._video_dictionary_cache.get(signature)
        if cached is not None:
            return cached
        logger.info(
            "Embedding %d dictionary videos from %s on the fly; embed them once with "
            "extract_dictionary_batch to reuse them across runs.",
            len(video_paths),
            directory,
        )
        features, names, kept = [], [], []
        for video_path in tqdm(video_paths, desc=f"Embedding dictionary ({directory.name})"):
            try:
                result = self.extract_dictionary(video_path)
            except Exception as e:
                logger.warning("Failed to embed %s: %s", video_path.name, e)
                continue
            features.append(result.feature)
            names.append(video_path.stem)
            kept.append(video_path)
        if not features:
            return None
        embedded = torch.from_numpy(np.stack(features)).float(), names, kept
        self._video_dictionary_cache[signature] = embedded
        return embedded

    def _check_dictionary_model(self, data, path) -> None:
        """Reject a dictionary entry saved by a different embedding model."""
        saved = str(data["embedder"]) if "embedder" in data else ""
        if saved and saved != self.embedder.name:
            raise ValidationError(
                f"{path} was embedded with {saved!r}, but this spotter uses "
                f"{self.embedder.name!r}. Rebuild the dictionary with the same model."
            )

    # ----- Mode 3: spotting -----

    def _match_segments(
        self,
        all_sims,
        frame_indices_np,
        fps,
        video_id,
        segments,
        dictionary,
        pool_fn,
        top_k,
    ):
        """Match segments against dictionary using a pre-computed similarity matrix."""
        results = []
        for seg in segments:
            seg_start = seg["start_frame"]
            seg_end = seg["end_frame"]

            win_idx = find_overlapping_windows(
                frame_indices_np, self.embedder.segment_length, seg_start, seg_end
            )

            if len(win_idx) == 0:
                results.append(
                    SegmentMatch(
                        segment_id=seg["segment_id"],
                        video_id=video_id,
                        start_frame=seg_start,
                        end_frame=seg_end,
                        start_ms=frame_to_ms(seg_start, fps),
                        end_ms=frame_to_ms(seg_end + 1, fps),  # end_frame is inclusive
                        start_timestamp=seg.get("start_timestamp", ""),
                        end_timestamp=seg.get("end_timestamp", ""),
                        num_windows=0,
                        top_glosses=[],
                    )
                )
                continue

            seg_sims = all_sims[win_idx]  # (N_overlap, N_dict)
            pooled = pool_fn(seg_sims)  # (N_dict,)

            k = min(top_k, pooled.shape[0])
            top_scores, top_indices = torch.topk(pooled, k)

            top_scores_cpu = top_scores.cpu()
            top_indices_cpu = top_indices.cpu()
            top_glosses = []
            for r in range(k):
                idx = int(top_indices_cpu[r])
                top_glosses.append(
                    {
                        "rank": r + 1,
                        "gloss": dictionary.glosses[idx],
                        "similarity": round(top_scores_cpu[r].item(), 4),
                        "dict_file": dictionary.filenames[idx],
                        "file_path": dictionary.file_paths[idx],
                        "source_dir": dictionary.source_dirs[idx],
                    }
                )

            results.append(
                SegmentMatch(
                    segment_id=seg["segment_id"],
                    video_id=video_id,
                    start_frame=seg_start,
                    end_frame=seg_end,
                    start_ms=frame_to_ms(seg_start, fps),
                    end_ms=frame_to_ms(seg_end + 1, fps),  # end_frame is inclusive
                    start_timestamp=seg.get("start_timestamp", ""),
                    end_timestamp=seg.get("end_timestamp", ""),
                    num_windows=len(win_idx),
                    top_glosses=top_glosses,
                )
            )

        return results

    @staticmethod
    def _build_metadata(dictionary, top_k, segment_pooling):
        """Build metadata dict for spotting results."""
        return {
            "dictionary_size": len(dictionary),
            "dictionary_dirs": list(dict.fromkeys(dictionary.source_dirs)),
            "top_k": top_k,
            "segment_pooling": segment_pooling,
            "feature_dim": int(dictionary.features.shape[1]),
        }

    def spot(
        self,
        features: ContinuousResult | str | Path | np.ndarray,
        segments: str | Path | list[dict],
        dictionary: DictionaryIndex,
        top_k: int = 20,
        segment_pooling: str = "max",
    ) -> SpottingResult:
        """Match continuous features against dictionary for each segment.

        Args:
            features: ContinuousResult, path to .npz, or (N, 768) array.
            segments: Path to segments JSON, or list of segment dicts for
                      a single video.
            dictionary: Loaded DictionaryIndex.
            top_k: Number of top matches per segment.
            segment_pooling: How to aggregate across windows: max, mean,
                             softmax_weighted.

        Returns:
            SpottingResult with matches per segment.
        """
        # Resolve features
        if isinstance(features, ContinuousResult):
            feats_np = features.features
            frame_indices_np = features.frame_indices
            fps = features.fps
        elif isinstance(features, (str, Path)):
            # allow_pickle stays False (default): only ndarray data is read.
            data = np.load(str(features))
            loaded: np.ndarray | None = None
            for key in ["latents", "features"]:
                if key in data:
                    loaded = data[key].astype(np.float32)
                    break
            if loaded is None:
                raise KeyError(
                    f"No feature array found in {features}: expected one of "
                    f"'latents'/'features', got {list(data.keys())}"
                )
            feats_np = loaded
            frame_indices_np = data["frame_indices"].astype(np.int64)
            fps = float(data.get("fps", 25.0))
        elif isinstance(features, np.ndarray):
            feats_np = features
            # A bare array carries no frame indices, so we fall back to the
            # default continuous-extraction stride (4) and fps (25). This is only
            # correct for features extracted with those settings.
            logger.warning(
                "spot() received a bare feature array without frame indices; "
                "assuming stride=4 and fps=25. Pass a ContinuousResult or an .npz "
                "with 'frame_indices'/'fps' for other extraction settings."
            )
            frame_indices_np = np.arange(len(features)) * 4
            fps = 25.0
        else:
            raise TypeError(f"Unsupported features type: {type(features)}")

        if feats_np.shape[1] != dictionary.features.shape[1]:
            raise ValidationError(
                f"Continuous features are {feats_np.shape[1]}-dim but the dictionary is "
                f"{dictionary.features.shape[1]}-dim: they come from different models."
            )

        # Move features to GPU, ensure fp32, and L2-normalize
        feats_gpu = torch.from_numpy(feats_np).float().to(self.embedder.device)
        feats_gpu = F.normalize(feats_gpu, dim=1)

        # Resolve segments
        if isinstance(segments, (str, Path)):
            all_video_segments = load_segments(segments)
        elif isinstance(segments, list):
            if len(segments) > 0 and "original_video_id" in segments[0]:
                vid = segments[0]["original_video_id"]
                all_video_segments = {vid: segments}
            else:
                all_video_segments = {"unknown": segments}
        else:
            raise TypeError(f"Unsupported segments type: {type(segments)}")

        # Compute full similarity matrix once (fused)
        with torch.inference_mode():
            all_sims = feats_gpu @ dictionary.features.T  # (N_windows, N_dict)

        pool_fn = SEGMENT_POOLING.get(segment_pooling)
        if pool_fn is None:
            raise ValidationError(
                f"Unknown segment pooling '{segment_pooling}'. "
                f"Choose from: {list(SEGMENT_POOLING.keys())}"
            )

        result_segments = []
        for video_id, segs in sorted(all_video_segments.items()):
            result_segments.extend(
                self._match_segments(
                    all_sims,
                    frame_indices_np,
                    fps,
                    video_id,
                    segs,
                    dictionary,
                    pool_fn,
                    top_k,
                )
            )

        metadata = self._build_metadata(dictionary, top_k, segment_pooling)
        return SpottingResult(segments=result_segments, metadata=metadata)

    def spot_segments(
        self,
        video_path: str | Path,
        segments: list[dict],
        dictionary: DictionaryIndex,
        top_k: int = 20,
        video_id: str = "unknown",
    ) -> SpottingResult:
        """Spot by extracting features from the middle 16 frames of each segment.

        Instead of continuous sliding-window extraction over the whole video,
        this reads only the centered SEGMENT_LENGTH frames per segment, extracts
        one feature vector each, and matches directly against the dictionary.

        Args:
            video_path: Path to the video file.
            segments: List of segment dicts with start_frame/end_frame keys.
            dictionary: Loaded DictionaryIndex.
            top_k: Number of top matches per segment.
            video_id: Identifier for the video in results.

        Returns:
            SpottingResult with matches per segment.
        """
        video_path = Path(video_path)
        features, seg_indices, fps = self.embedder.embed_segment_crops(video_path, segments)

        # L2-normalize and compute similarities
        features = F.normalize(features, dim=1)
        with torch.inference_mode():
            sims = features @ dictionary.features.T  # (N_segments, N_dict)

        # Build results per segment
        result_segments = []
        for i in range(len(segments)):
            seg = segments[seg_indices[i]]
            seg_sims = sims[i]  # (N_dict,)

            k = min(top_k, seg_sims.shape[0])
            top_scores, top_indices = torch.topk(seg_sims, k)

            top_scores_cpu = top_scores.cpu()
            top_indices_cpu = top_indices.cpu()
            top_glosses = []
            for r in range(k):
                idx = int(top_indices_cpu[r])
                top_glosses.append(
                    {
                        "rank": r + 1,
                        "gloss": dictionary.glosses[idx],
                        "similarity": round(top_scores_cpu[r].item(), 4),
                        "dict_file": dictionary.filenames[idx],
                        "file_path": dictionary.file_paths[idx],
                        "source_dir": dictionary.source_dirs[idx],
                    }
                )

            result_segments.append(
                SegmentMatch(
                    segment_id=seg.get("segment_id", i),
                    video_id=video_id,
                    start_frame=seg["start_frame"],
                    end_frame=seg["end_frame"],
                    start_ms=frame_to_ms(seg["start_frame"], fps),
                    end_ms=frame_to_ms(seg["end_frame"] + 1, fps),  # end_frame is inclusive
                    start_timestamp=seg.get("start_timestamp", ""),
                    end_timestamp=seg.get("end_timestamp", ""),
                    num_windows=1,
                    top_glosses=top_glosses,
                )
            )

        metadata = self._build_metadata(dictionary, top_k, "segment_middle")
        metadata["extraction_method"] = "middle_frames"
        metadata["segment_length"] = self.embedder.segment_length
        return SpottingResult(segments=result_segments, metadata=metadata)

    def spot_from_video(
        self,
        video_path: str | Path,
        segments_json: str | Path,
        dictionary_dirs: list[str | Path],
        top_k: int = 20,
        stride: int = 4,
        segment_pooling: str = "max",
        dict_feature_key: str = "best_latent",
    ) -> SpottingResult:
        """End-to-end: extract features then spot against dictionary.

        Keeps features on GPU throughout -- no intermediate disk I/O.

        Args:
            video_path: Path to continuous sign video.
            segments_json: Path to segments JSON.
            dictionary_dirs: List of .pt files and/or .npz directories.
            top_k: Number of top matches per segment.
            stride: Frame stride for continuous extraction.
            segment_pooling: Segment-level pooling strategy.
            dict_feature_key: Key in dictionary .npz files.

        Returns:
            SpottingResult with matches per segment.
        """
        dictionary = self.load_dictionary(dictionary_dirs, feature_key=dict_feature_key)
        continuous = self.extract_continuous(video_path, stride=stride)

        segments = segments_for_video(segments_json, video_path)

        return self.spot(
            features=continuous,
            segments=segments,
            dictionary=dictionary,
            top_k=top_k,
            segment_pooling=segment_pooling,
        )

    def spot_batch(
        self,
        features_dir: str | Path,
        segments_json: str | Path,
        dictionary_dirs: list[str | Path],
        output_path: str | Path,
        top_k: int = 20,
        segment_pooling: str = "max",
        feature_key: str = "latents",
        dict_feature_key: str = "best_latent",
    ) -> SpottingResult:
        """Batch spotting over pre-extracted features.

        Loads pre-extracted continuous features from features_dir and
        matches against the dictionary for all segments.
        """
        dictionary = self.load_dictionary(dictionary_dirs, feature_key=dict_feature_key)
        all_video_segments = load_segments(segments_json)

        features_dir = Path(features_dir)
        all_segment_matches = []

        pool_fn = SEGMENT_POOLING.get(segment_pooling)
        if pool_fn is None:
            raise ValidationError(
                f"Unknown segment pooling '{segment_pooling}'. "
                f"Choose from: {list(SEGMENT_POOLING.keys())}"
            )

        for video_id in sorted(all_video_segments.keys()):
            npz_path = features_dir / f"{video_id}.npz"
            if not npz_path.exists():
                logger.warning("%s not found, skipping %s", npz_path, video_id)
                continue

            # allow_pickle defaults to False: these .npz files hold only plain
            # ndarray data and may be shared between researchers, so object
            # pickling must stay off (pickle in .npz is an RCE vector).
            data = np.load(npz_path)
            feats_np = None
            for key in [feature_key, "latents", "features"]:
                if key in data:
                    feats_np = data[key].astype(np.float32)
                    break
            if feats_np is None:
                raise KeyError(
                    f"No feature array found in {npz_path}: expected one of "
                    f"{[feature_key, 'latents', 'features']}, got {list(data.keys())}"
                )
            self._check_dictionary_model(data, npz_path)
            if feats_np.shape[1] != dictionary.features.shape[1]:
                raise ValidationError(
                    f"{npz_path} features are {feats_np.shape[1]}-dim but the dictionary is "
                    f"{dictionary.features.shape[1]}-dim: they come from different models."
                )
            frame_indices_np = data["frame_indices"].astype(np.int64)
            fps = float(data.get("fps", 25.0))

            feats_gpu = torch.from_numpy(feats_np).float().to(self.embedder.device)
            feats_gpu = F.normalize(feats_gpu, dim=1)

            with torch.inference_mode():
                all_sims = feats_gpu @ dictionary.features.T

            all_segment_matches.extend(
                self._match_segments(
                    all_sims,
                    frame_indices_np,
                    fps,
                    video_id,
                    all_video_segments[video_id],
                    dictionary,
                    pool_fn,
                    top_k,
                )
            )

            logger.info(
                "%s: %d segments processed",
                video_id,
                len(all_video_segments[video_id]),
            )

        metadata = self._build_metadata(dictionary, top_k, segment_pooling)
        result = SpottingResult(segments=all_segment_matches, metadata=metadata)
        result.save_json(output_path)
        logger.info("Results saved to %s", output_path)
        return result
