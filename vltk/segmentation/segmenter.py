"""
Sign language video segmentation.

Wrapper around the SignSegmentor model for automatic sign boundary detection.

Configuration:
    Set VLTK_SEGMENTOR_PATH environment variable to point to the SignSegmentor
    repository containing model code. Alternatively, pass the path to the
    SignSegmenter constructor.

Example:
    export VLTK_SEGMENTOR_PATH=/path/to/SignSegmentor
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from vltk.data.core import Segment, SegmentList

# Default paths - can be overridden via environment variable
DEFAULT_SEGMENTOR_PATHS = [
    os.environ.get("VLTK_SEGMENTOR_PATH", ""),
    "/vol/research/extol/SignSegmentor",  # Research cluster location
    str(Path.home() / "Projects" / "SignSegmentor"),  # Common dev location
]

# Constants from SignSegmentor
OUT_SIGN_TOKEN = 0  # Background/no sign
IN_SIGN_TOKEN = 1  # Inside sign (active)
BEGIN_TOKEN = 2  # Sign boundary


def _find_segmentor_path(custom_path: str | Path | None = None) -> Path | None:
    """
    Find the SignSegmentor installation path.

    Args:
        custom_path: Optional user-specified path to check first

    Returns:
        Path to SignSegmentor if found, None otherwise
    """
    paths_to_check = []

    # Add custom path first if provided
    if custom_path:
        paths_to_check.append(Path(custom_path))

    # Add default paths
    for p in DEFAULT_SEGMENTOR_PATHS:
        if p:
            paths_to_check.append(Path(p))

    # Find first existing path with models directory
    for path in paths_to_check:
        try:
            if path.exists() and (path / "models").exists():
                return path
        except (PermissionError, OSError):
            # Skip paths we can't access
            continue

    return None


class SignSegmenter:
    """
    Automatic sign language video segmenter.

    Uses a transformer-based model trained on sign language corpora
    to detect sign boundaries in continuous videos.

    Configuration:
        The segmenter requires access to the SignSegmentor repository for model code.
        Configure the path via:
        1. VLTK_SEGMENTOR_PATH environment variable
        2. segmentor_path argument to constructor
        3. Default locations: /vol/research/extol/SignSegmentor, ~/Projects/SignSegmentor

    Example:
        >>> segmenter = SignSegmenter()
        >>> segmenter.load_model("/path/to/checkpoint.ckpt")
        >>> segments = segmenter.segment(angle_features, hamer_features)
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        device: str = "cuda",
        segmentor_path: str | Path | None = None,
    ):
        """
        Initialize segmenter.

        Args:
            model_path: Path to model checkpoint
            config_path: Path to config file
            device: Device to run on ('cuda' or 'cpu')
            segmentor_path: Path to SignSegmentor repository (overrides env var)
        """
        self.device = device
        self.model = None
        self.config = None
        self.segmentor_path = _find_segmentor_path(segmentor_path)

        if model_path is not None:
            self.load_model(model_path, config_path)

    def load_model(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
    ):
        """
        Load segmenter model from checkpoint.

        Args:
            model_path: Path to .ckpt file
            config_path: Optional path to config YAML

        Raises:
            RuntimeError: If SignSegmentor path not found or model fails to load
        """
        try:
            import torch
            import yaml
        except ImportError:
            raise ImportError("torch and pyyaml required: pip install torch pyyaml")

        model_path = Path(model_path)

        # Load config if provided
        if config_path is not None:
            with open(config_path) as f:
                self.config = yaml.safe_load(f)

        # Import model class (from SignSegmentor)
        # This requires the SignSegmentor code to be available
        try:
            import sys

            # Use configured path or try to find it
            if self.segmentor_path is None:
                self.segmentor_path = _find_segmentor_path()

            if self.segmentor_path is None:
                raise RuntimeError(
                    "SignSegmentor not found. Set VLTK_SEGMENTOR_PATH environment variable "
                    "or pass segmentor_path to SignSegmenter constructor. "
                    "Expected to find a 'models' directory inside the SignSegmentor path."
                )

            if str(self.segmentor_path) not in sys.path:
                sys.path.insert(0, str(self.segmentor_path))

            from models import Transformer_Encoder

            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)

            # Extract model config from checkpoint or use defaults
            if self.config is None:
                self.config = {
                    "model": {
                        "hidden_size": 512,
                        "ff_size": 1024,
                        "num_heads": 4,
                        "num_layers": 4,
                        "dropout": 0.2,
                    },
                    "data": {
                        "window_size": 50,
                        "stride": 50,
                        "subsample_pose": 2,
                    },
                }

            # Initialize model
            self.model = Transformer_Encoder(self.config)
            self.model.load_state_dict(checkpoint["state_dict"], strict=False)
            self.model.to(self.device)
            self.model.eval()

        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def segment(
        self,
        angle_features: np.ndarray,
        hamer_features: np.ndarray,
        fps: float = 25.0,
        min_segment_duration: float = 0.1,
    ) -> SegmentList:
        """
        Segment a video given extracted features.

        Args:
            angle_features: Body angle features (T, 104)
            hamer_features: HaMeR hand features (T, 288)
            fps: Video frame rate
            min_segment_duration: Minimum segment duration in seconds

        Returns:
            SegmentList with detected sign boundaries
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        import torch

        # Align feature lengths
        min_len = min(len(angle_features), len(hamer_features))
        angle_features = angle_features[:min_len]
        hamer_features = hamer_features[:min_len]

        # Convert to tensors
        angles = torch.from_numpy(angle_features).float().to(self.device)
        hamer = torch.from_numpy(hamer_features).float().to(self.device)

        # Run inference
        with torch.no_grad():
            predictions = self.model.inference_hamer(angles, hamer)

        # Convert predictions to numpy
        pred_array = predictions.cpu().numpy()

        # Convert frame predictions to segments
        return self._predictions_to_segments(pred_array, fps, min_segment_duration)

    def segment_from_files(
        self,
        angle_path: str | Path,
        hamer_path: str | Path,
        fps: float = 25.0,
        min_segment_duration: float = 0.1,
    ) -> SegmentList:
        """
        Segment a video from feature files.

        Args:
            angle_path: Path to angle features (.pt file)
            hamer_path: Path to HaMeR features (.lzma file)
            fps: Video frame rate
            min_segment_duration: Minimum segment duration

        Returns:
            SegmentList with detected sign boundaries
        """
        import lzma
        import pickle

        import torch

        # Load angle features
        angle_data = torch.load(angle_path)
        if isinstance(angle_data, dict):
            # Concatenate body, right, and left angles
            angles = np.concatenate(
                [
                    angle_data.get("body_angles", np.zeros((1, 22))),
                    angle_data.get("right_angles", np.zeros((1, 41))),
                    angle_data.get("left_angles", np.zeros((1, 41))),
                ],
                axis=-1,
            )
        else:
            angles = angle_data.numpy() if hasattr(angle_data, "numpy") else angle_data

        # Load HaMeR features
        with lzma.open(hamer_path, "rb") as f:
            hamer_data = pickle.load(f)
        hamer = hamer_data.get("features", hamer_data)

        return self.segment(angles, hamer, fps, min_segment_duration)

    def _predictions_to_segments(
        self,
        predictions: np.ndarray,
        fps: float,
        min_duration: float,
    ) -> SegmentList:
        """Convert frame-wise predictions to segment list."""
        segments = []
        subsample = self.config.get("data", {}).get("subsample_pose", 2)

        # Upsample predictions if subsampled
        if subsample > 1:
            predictions = np.repeat(predictions, subsample)

        # Find contiguous active regions (class 1 or 2)
        active_mask = (predictions == IN_SIGN_TOKEN) | (predictions == BEGIN_TOKEN)

        # Find boundaries
        changes = np.diff(active_mask.astype(int))
        starts = np.where(changes == 1)[0] + 1
        ends = np.where(changes == -1)[0] + 1

        # Handle edge cases
        if active_mask[0]:
            starts = np.concatenate([[0], starts])
        if active_mask[-1]:
            ends = np.concatenate([ends, [len(active_mask)]])

        # Create segments
        for start_frame, end_frame in zip(starts, ends):
            start_sec = start_frame / fps
            end_sec = end_frame / fps

            # Filter by minimum duration
            if end_sec - start_sec >= min_duration:
                segments.append(
                    Segment(
                        start=start_sec,
                        end=end_sec,
                        label=None,
                        tier="Sign",
                        confidence=None,
                    )
                )

        return SegmentList(segments)


def segment_video(
    angle_path: str | Path,
    hamer_path: str | Path,
    model_path: str | Path | None = None,
    config_path: str | Path | None = None,
    fps: float = 25.0,
    min_segment_duration: float = 0.1,
    device: str = "cuda",
    segmentor_path: str | Path | None = None,
) -> SegmentList:
    """
    Convenience function to segment a video.

    Args:
        angle_path: Path to angle features
        hamer_path: Path to HaMeR features
        model_path: Path to model checkpoint (uses default if None)
        config_path: Path to config file
        fps: Video frame rate
        min_segment_duration: Minimum segment duration
        device: Device to run on
        segmentor_path: Path to SignSegmentor repository (overrides env var)

    Returns:
        SegmentList with detected sign boundaries

    Raises:
        FileNotFoundError: If model checkpoint not found

    Example:
        >>> segments = segment_video(
        ...     "video_uplift.pt",
        ...     "video_hamer.lzma",
        ...     fps=25.0
        ... )
        >>> segments.to_elan("output.eaf", video_path="video.mp4")
    """
    # Find segmentor path first
    resolved_segmentor_path = _find_segmentor_path(segmentor_path)

    # Default model path - first try bundled weights, then search
    if model_path is None:
        # Try bundled weights first
        try:
            from vltk.extraction.weights import get_weight_path

            bundled = get_weight_path("segmentor")
            if bundled:
                model_path = bundled
        except ImportError:
            pass

    if model_path is None:
        checkpoint_paths_to_check = []

        # Check configured segmentor path
        if resolved_segmentor_path is not None:
            checkpoint_paths_to_check.append(resolved_segmentor_path / "checkpoints")

        # Check common checkpoint locations
        checkpoint_paths_to_check.extend(
            [
                Path("/vol/research/extol/SignSegmentor/checkpoints"),
                Path.home() / "Projects" / "SignSegmentor" / "checkpoints",
            ]
        )

        for checkpoint_dir in checkpoint_paths_to_check:
            if checkpoint_dir.exists():
                ckpt_files = list(checkpoint_dir.glob("**/*.ckpt"))
                if ckpt_files:
                    model_path = ckpt_files[0]
                    break

        if model_path is None:
            raise FileNotFoundError(
                "No model checkpoint found. Please specify model_path or set "
                "VLTK_SEGMENTOR_PATH to point to SignSegmentor repository."
            )

    segmenter = SignSegmenter(device=device, segmentor_path=resolved_segmentor_path)
    segmenter.load_model(model_path, config_path)

    return segmenter.segment_from_files(
        angle_path,
        hamer_path,
        fps=fps,
        min_segment_duration=min_segment_duration,
    )


def postprocess_segments(
    segments: SegmentList,
    merge_threshold: float = 0.1,
    min_gap: float = 0.05,
) -> SegmentList:
    """
    Post-process segments by merging close segments and filtering.

    Args:
        segments: Input segments
        merge_threshold: Maximum gap to merge segments
        min_gap: Minimum gap to keep between segments

    Returns:
        Processed SegmentList
    """
    if len(segments) == 0:
        return segments

    sorted_segs = segments.sorted()
    merged = []
    current = sorted_segs[0]

    for seg in sorted_segs[1:]:
        gap = seg.start - current.end

        if gap <= merge_threshold:
            # Merge segments
            current = Segment(
                start=current.start,
                end=seg.end,
                label=current.label or seg.label,
                tier=current.tier,
                confidence=(
                    max(current.confidence or 0, seg.confidence or 0)
                    if current.confidence or seg.confidence
                    else None
                ),
            )
        else:
            merged.append(current)
            current = seg

    merged.append(current)

    return SegmentList(merged)
