"""
SignRep model wrapper for computing sign language video embeddings.

SignRep is a self-supervised model trained to produce meaningful
embeddings for sign language video segments.

The SignRep model architecture is bundled with VLTK in the
signrep_models subpackage, making this module fully self-contained.

Reference:
    Momeni et al. "SignRep: Representation Learning for Sign Language"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

def _get_default_checkpoint() -> Path:
    """Get default SignRep checkpoint from weight system or bundled location."""
    # Use the centralized weight system for resolution
    from vltk.extraction.weights import get_weight_path

    path = get_weight_path("signrep_checkpoint")
    if path:
        return path

    # Fallback to direct path if weight system doesn't find it
    bundled = Path(__file__).parent.parent / "weights" / "signrep" / "ckpt.pt"
    return bundled


DEFAULT_CHECKPOINT = _get_default_checkpoint()


@dataclass
class SignRepConfig:
    """Configuration for SignRep model."""

    checkpoint_path: str | Path = field(default_factory=lambda: DEFAULT_CHECKPOINT)
    device: str = "cuda"
    segment_length: int = 16  # Number of frames per segment
    stride: int = 2  # Stride between segments
    out_dim: int = 768
    mask_ratio: float = 0.0

    # Model architecture parameters
    backbone_params: dict[str, Any] = field(
        default_factory=lambda: {
            "drop_path_rate": 0.1,
            "num_cls_tokens": 0,
        }
    )

    cls_head_params: dict[str, Any] = field(
        default_factory=lambda: {
            "latents_params": {"hidden_dim": 512, "out_dim": 384},
            "total_frames": 16,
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
        }
    )


class SignRepEmbedder:
    """
    SignRep model wrapper for computing video embeddings.

    This class provides a high-level interface for:
    - Loading the SignRep model
    - Extracting embeddings from video files
    - Extracting embeddings from pre-loaded frames
    - Batch processing multiple videos

    Example:
        embedder = SignRepEmbedder()

        # Single video
        embedding = embedder.embed_video("video.mp4")

        # Multiple videos
        embeddings = embedder.embed_videos(["video1.mp4", "video2.mp4"])

        # From frames (T, H, W, C) numpy array
        embedding = embedder.embed_frames(frames)
    """

    def __init__(
        self,
        config: SignRepConfig | None = None,
        lazy_load: bool = True,
    ):
        """
        Initialize SignRep embedder.

        Args:
            config: Model configuration. Uses defaults if not provided.
            lazy_load: If True, delay loading model until first use.
        """
        self.config = config or SignRepConfig()
        self._model = None
        self._transform = None
        self._torch = None
        self._cv2 = None

        if not lazy_load:
            self._load_model()

    def _load_model(self):
        """Load the SignRep model."""
        if self._model is not None:
            return

        import torch

        self._torch = torch

        # Import from bundled signrep_models package (no external dependencies)
        try:
            from vltk.embedding.signrep_models.augmentation.video_transform import (
                Transformation,
            )
            from vltk.embedding.signrep_models.final_model import Model
        except ImportError as e:
            logger.error(f"Failed to import SignRep model: {e}")
            raise ImportError(
                f"SignRep model components not found. This is an internal error. "
                f"Please reinstall VLTK: pip install -e '.[analysis]'. Error: {e}"
            ) from e

        # Build model
        model_params = {
            "ckpt_dir": None,
            "backbone_params": self.config.backbone_params,
            "out_dim": self.config.out_dim,
            "mask_ratio": self.config.mask_ratio,
            "init_weights": False,
            "cls_head_params": self.config.cls_head_params,
        }

        self._model = Model(**model_params)

        # Load checkpoint
        ckpt_path = Path(self.config.checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        try:
            # SECURITY: Use weights_only=True to prevent arbitrary code execution
            # during deserialization. This restricts loading to tensor data only.
            checkpoint = torch.load(ckpt_path, map_location=self.config.device, weights_only=True)
            load_result = self._model.load_state_dict(checkpoint["model"])
        except Exception:
            if hasattr(self, "_model"):
                del self._model
                self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        logger.info(f"Loaded SignRep checkpoint: {load_result}")

        # Move to device
        if self.config.device == "cuda" and torch.cuda.is_available():
            self._model.cuda()
        elif self.config.device != "cpu":
            logger.warning(f"Device {self.config.device} not available, using CPU")

        self._model.eval()
        self._transform = Transformation()

        logger.info("SignRep model loaded successfully")

    def _load_video(self, video_path: str | Path) -> np.ndarray:
        """Load video frames as numpy array."""
        import cv2

        self._cv2 = cv2

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        frames = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)

        cap.release()

        if not frames:
            raise ValueError(f"Could not read any frames from {video_path}")

        return np.array(frames)

    def embed_video(
        self,
        video_path: str | Path,
        aggregation: str = "mean",
        return_all_segments: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """
        Compute embedding for a video file.

        Args:
            video_path: Path to video file
            aggregation: How to aggregate segment embeddings ('mean', 'max', 'first', 'last')
            return_all_segments: If True, return all segment embeddings

        Returns:
            If return_all_segments: dict with 'embedding' and 'segments' keys
            Otherwise: Single embedding vector (768-dim by default)
        """
        frames = self._load_video(video_path)
        return self.embed_frames(frames, aggregation, return_all_segments)

    def embed_frames(
        self,
        frames: np.ndarray,
        aggregation: str = "mean",
        return_all_segments: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """
        Compute embedding from video frames.

        Args:
            frames: Video frames as (T, H, W, C) numpy array
            aggregation: How to aggregate segment embeddings
            return_all_segments: If True, return all segment embeddings

        Returns:
            Embedding vector or dict with all segments
        """
        self._load_model()
        torch = self._torch

        # Transform frames
        transformed = self._transform.aug_video(list(frames))  # T x 3 x 224 x 224

        segment_features = []
        segment_latents = []

        stride = self.config.stride
        seg_len = self.config.segment_length

        for i in range(0, transformed.shape[0], stride):
            segment = transformed[i : i + seg_len]
            if segment.shape[0] < seg_len:
                continue

            # Add batch dim and permute: B x 3 x T x H x W
            segment = segment.unsqueeze(0).permute(0, 2, 1, 3, 4)

            with torch.no_grad():
                if self.config.device == "cuda" and torch.cuda.is_available():
                    segment = segment.cuda()

                output = self._model(segment)
                features = output["features"][0].cpu().numpy()
                latents = output["latent"][0].cpu().numpy()

                segment_features.append(features)
                segment_latents.append(latents)

        if not segment_features:
            raise ValueError("Video too short to extract any segments")

        features_array = np.array(segment_features)
        latents_array = np.array(segment_latents)

        # Aggregate
        if aggregation == "mean":
            embedding = features_array.mean(axis=0)
        elif aggregation == "max":
            embedding = features_array.max(axis=0)
        elif aggregation == "first":
            embedding = features_array[0]
        elif aggregation == "last":
            embedding = features_array[-1]
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        if return_all_segments:
            return {
                "embedding": embedding,
                "segments": features_array,
                "latents": latents_array,
                "num_segments": len(segment_features),
            }

        return embedding

    def embed_videos(
        self,
        video_paths: list[str | Path],
        aggregation: str = "mean",
        show_progress: bool = True,
    ) -> dict[str, np.ndarray]:
        """
        Compute embeddings for multiple videos.

        Args:
            video_paths: List of video file paths
            aggregation: How to aggregate segment embeddings
            show_progress: Whether to show progress bar

        Returns:
            Dictionary mapping video path to embedding
        """
        results = {}

        if show_progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(video_paths, desc="Embedding videos")
            except ImportError:
                iterator = video_paths
        else:
            iterator = video_paths

        for path in iterator:
            path_str = str(path)
            try:
                results[path_str] = self.embed_video(path, aggregation)
            except Exception as e:
                logger.warning(f"Failed to embed {path}: {e}")
                results[path_str] = None

        return results

    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.config.out_dim

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None
