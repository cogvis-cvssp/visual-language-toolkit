"""
Sign language video segmentation.

Uses the bundled SignSegmentor model for automatic sign boundary detection.
The model code is bundled in vltk.segmentation._signsegmentor.

Example:
    from vltk.segmentation import SignSegmenter

    segmenter = SignSegmenter()
    segmenter.load_model("/path/to/checkpoint.ckpt")
    segments = segmenter.segment(angle_features, hamer_features)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vltk.data.core import Segment, SegmentList
from vltk.exceptions import ConfigurationError, ExtractionError, VLTKFileNotFoundError

# SECURITY: Restricted unpickler to prevent arbitrary code execution
# Only allows safe types: numpy arrays, basic Python types (dict, list, tuple, etc.)


def _get_restricted_unpickler():
    """Return the RestrictedUnpickler class (lazy import of pickle)."""
    import pickle

    class _RestrictedUnpickler(pickle.Unpickler):
        """Unpickler that only allows numpy arrays + builtins."""

        ALLOWED_MODULES = {
            "numpy": {
                "ndarray",
                "dtype",
                "float64",
                "float32",
                "int64",
                "int32",
                "int16",
                "int8",
                "uint8",
                "bool_",
            },
            "numpy.core.multiarray": {"_reconstruct", "scalar"},
            "numpy._core.multiarray": {"_reconstruct", "scalar"},
            "numpy.core.numeric": {"*"},
            "numpy._core.numeric": {"*"},
            "builtins": {
                "dict",
                "list",
                "tuple",
                "set",
                "frozenset",
                "str",
                "bytes",
                "int",
                "float",
                "bool",
                "complex",
                "slice",
                "range",
            },
            "collections": {"OrderedDict"},
            "_codecs": {"encode"},
        }

        def find_class(self, module, name):
            if module.startswith("numpy"):
                import numpy

                if hasattr(numpy, name):
                    return getattr(numpy, name)
                parts = module.split(".")
                obj = numpy
                for part in parts[1:]:
                    if hasattr(obj, part):
                        obj = getattr(obj, part)
                if hasattr(obj, name):
                    return getattr(obj, name)

            if module in self.ALLOWED_MODULES:
                allowed = self.ALLOWED_MODULES[module]
                if "*" in allowed or name in allowed:
                    return super().find_class(module, name)

            raise ValueError(
                f"Restricted unpickling: '{module}.{name}' is not allowed. "
                "Only numpy arrays and basic Python types are permitted."
            )

    return _RestrictedUnpickler


def _safe_pickle_load(file_obj):
    """Safely load pickle files with restricted unpickling."""
    return _get_restricted_unpickler()(file_obj).load()


def _safe_load_pt(path):
    """
    Safely load a .pt file containing numpy arrays (not torch tensors).

    Uses torch.load with a restricted pickle_module to prevent
    arbitrary code execution from malicious .pt files.
    """
    import pickle
    import types

    import torch

    safe_pickle = types.ModuleType("safe_pickle")
    safe_pickle.Unpickler = _get_restricted_unpickler()  # type: ignore[attr-defined]
    safe_pickle.load = pickle.load  # type: ignore[attr-defined]

    return torch.load(path, map_location="cpu", pickle_module=safe_pickle)


# Angle feature dimensions from the extraction pipeline
BODY_ANGLE_DIM = 22
HAND_ANGLE_DIM = 41


def load_segmentation_features(angle_path, hamer_path):
    """
    Load angle and HaMeR features for segmentation.

    Args:
        angle_path: Path to angle features (.pt file)
        hamer_path: Path to HaMeR features (.lzma file)

    Returns:
        Tuple of (angles, hamer) as numpy arrays.
    """
    import lzma

    angle_data = _safe_load_pt(angle_path)
    if isinstance(angle_data, dict):
        angles = np.concatenate(
            [
                angle_data.get("body_angles", np.zeros((1, BODY_ANGLE_DIM))),
                angle_data.get("right_angles", np.zeros((1, HAND_ANGLE_DIM))),
                angle_data.get("left_angles", np.zeros((1, HAND_ANGLE_DIM))),
            ],
            axis=-1,
        )
    else:
        angles = angle_data.numpy() if hasattr(angle_data, "numpy") else angle_data

    with lzma.open(hamer_path, "rb") as f:
        hamer_data = _safe_pickle_load(f)
    hamer = hamer_data.get("features", hamer_data)

    return angles, hamer


# Constants from SignSegmentor
OUT_SIGN_TOKEN = 0  # Background/no sign
IN_SIGN_TOKEN = 1  # Inside sign (active)
BEGIN_TOKEN = 2  # Sign boundary


class SignSegmenter:
    """
    Automatic sign language video segmenter.

    Uses a transformer-based model trained on sign language corpora
    to detect sign boundaries in continuous videos.

    The model code is bundled in vltk.segmentation._signsegmentor,
    so no external dependencies are required.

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
    ):
        """
        Initialize segmenter.

        Args:
            model_path: Path to model checkpoint
            config_path: Path to config file
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device
        self.model = None
        self.config = None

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
            ExtractionError: If model fails to load
        """
        try:
            import yaml
        except ImportError:
            raise ImportError("pyyaml required: pip install pyyaml")

        model_path = Path(model_path)

        # Load config if provided
        if config_path is not None:
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            # Use defaults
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

        # Import inference model from bundled SignSegmentor code
        try:
            from vltk.segmentation._signsegmentor.inference import SignSegmentorInference

            # Load model using the inference class
            self.model = SignSegmentorInference.from_checkpoint(
                str(model_path),
                device=self.device,
                config=self.config,
            )

        except Exception as e:
            raise ExtractionError(f"Failed to load model: {e}")

    def segment(
        self,
        angle_features: np.ndarray,
        hamer_features: np.ndarray,
        fps: float = 25.0,
        min_segment_duration: float = 0.1,
        compute_confidence: bool = True,
    ) -> SegmentList:
        """
        Segment a video given extracted features.

        Args:
            angle_features: Body angle features (T, 104)
            hamer_features: HaMeR hand features (T, 288)
            fps: Video frame rate
            min_segment_duration: Minimum segment duration in seconds
            compute_confidence: If True, compute per-segment confidence scores

        Returns:
            SegmentList with detected sign boundaries and confidence scores
        """
        if self.model is None:
            raise ConfigurationError("Model not loaded. Call load_model() first.")

        import torch

        # Align feature lengths
        min_len = min(len(angle_features), len(hamer_features))
        angle_features = angle_features[:min_len]
        hamer_features = hamer_features[:min_len]

        # Convert to tensors
        angles = torch.from_numpy(angle_features).float()
        hamer = torch.from_numpy(hamer_features).float()

        # Get config values
        window_size = self.config.get("data", {}).get("window_size", 50)
        subsample = self.config.get("data", {}).get("subsample_pose", 2)

        # Subsample features to match training resolution (model was trained
        # on subsampled data). _predictions_to_segments will upsample back.
        if subsample > 1:
            angles = angles[::subsample]
            hamer = hamer[::subsample]

        # Run inference
        with torch.no_grad():
            if compute_confidence:
                predictions, logits = self.model.inference_hamer(
                    angles, hamer, window_size=window_size, subsample=subsample, return_logits=True
                )
                # Convert logits to probabilities
                probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()
            else:
                predictions = self.model.inference_hamer(
                    angles, hamer, window_size=window_size, subsample=subsample
                )
                probs = None

        # Convert predictions to numpy
        pred_array = predictions.cpu().numpy()

        # Convert frame predictions to segments with confidence
        return self._predictions_to_segments(
            pred_array, fps, min_segment_duration, frame_probs=probs
        )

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
        angles, hamer = load_segmentation_features(angle_path, hamer_path)
        return self.segment(angles, hamer, fps, min_segment_duration)

    def segment_with_details(
        self,
        angle_features: np.ndarray,
        hamer_features: np.ndarray,
        fps: float = 25.0,
        min_segment_duration: float = 0.1,
        confidence_threshold: float = 0.5,
    ) -> dict:
        """
        Segment a video and return detailed per-frame information.

        Args:
            angle_features: Body angle features (T, 104)
            hamer_features: HaMeR hand features (T, 288)
            fps: Video frame rate
            min_segment_duration: Minimum segment duration in seconds
            confidence_threshold: Threshold for active class probability

        Returns:
            Dictionary with:
            - segments: SegmentList with detected segments
            - frame_predictions: Per-frame class predictions (T,)
            - frame_confidences: Per-frame confidence scores (T,)
            - frame_probabilities: Per-frame class probabilities (T, 3)
            - boundary_uncertainties: Uncertainty estimates at segment boundaries
        """
        if self.model is None:
            raise ConfigurationError("Model not loaded. Call load_model() first.")

        import torch

        # Align feature lengths
        min_len = min(len(angle_features), len(hamer_features))
        angle_features = angle_features[:min_len]
        hamer_features = hamer_features[:min_len]

        # Convert to tensors
        angles = torch.from_numpy(angle_features).float()
        hamer = torch.from_numpy(hamer_features).float()

        # Get config values
        window_size = self.config.get("data", {}).get("window_size", 50)
        subsample = self.config.get("data", {}).get("subsample_pose", 2)

        # Subsample features to match training resolution
        if subsample > 1:
            angles = angles[::subsample]
            hamer = hamer[::subsample]

        # Run inference with logits
        with torch.no_grad():
            predictions, logits = self.model.inference_hamer(
                angles, hamer, window_size=window_size, subsample=subsample, return_logits=True
            )
            # Convert logits to probabilities
            probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()

        pred_array = predictions.cpu().numpy()

        # Upsample if needed
        if subsample > 1:
            pred_array_upsampled = np.repeat(pred_array, subsample)
            probs_upsampled = np.repeat(probs, subsample, axis=0)
        else:
            pred_array_upsampled = pred_array
            probs_upsampled = probs

        # Per-frame confidence: max probability of predicted class
        frame_confidences = np.max(probs_upsampled, axis=-1)

        # Active class probability (sum of IN_SIGN and BEGIN)
        active_probs = probs_upsampled[:, IN_SIGN_TOKEN] + probs_upsampled[:, BEGIN_TOKEN]

        # Get segments
        segments = self._predictions_to_segments(
            pred_array, fps, min_segment_duration, frame_probs=probs
        )

        # Compute boundary uncertainties
        boundary_uncertainties = self._compute_boundary_uncertainties(
            segments, probs_upsampled, fps
        )

        return {
            "segments": segments,
            "frame_predictions": pred_array_upsampled,
            "frame_confidences": frame_confidences,
            "frame_probabilities": probs_upsampled,
            "active_probabilities": active_probs,
            "boundary_uncertainties": boundary_uncertainties,
        }

    def segment_multi_threshold(
        self,
        angle_features: np.ndarray,
        hamer_features: np.ndarray,
        fps: float = 25.0,
        min_segment_duration: float = 0.1,
        thresholds: list[float] | None = None,
    ) -> dict[float, SegmentList]:
        """
        Segment with multiple probability thresholds.

        Instead of using argmax, this method uses probability thresholds
        to determine active regions. Lower thresholds yield more/longer
        segments; higher thresholds yield fewer/shorter segments.

        Args:
            angle_features: Body angle features (T, 104)
            hamer_features: HaMeR hand features (T, 288)
            fps: Video frame rate
            min_segment_duration: Minimum segment duration in seconds
            thresholds: List of probability thresholds (default: [0.3, 0.5, 0.7])

        Returns:
            Dictionary mapping threshold -> SegmentList
        """
        if self.model is None:
            raise ConfigurationError("Model not loaded. Call load_model() first.")

        if thresholds is None:
            thresholds = [0.3, 0.5, 0.7]

        import torch

        # Align feature lengths
        min_len = min(len(angle_features), len(hamer_features))
        angle_features = angle_features[:min_len]
        hamer_features = hamer_features[:min_len]

        # Convert to tensors
        angles = torch.from_numpy(angle_features).float()
        hamer = torch.from_numpy(hamer_features).float()

        # Get config values
        window_size = self.config.get("data", {}).get("window_size", 50)
        subsample = self.config.get("data", {}).get("subsample_pose", 2)

        # Subsample features to match training resolution
        if subsample > 1:
            angles = angles[::subsample]
            hamer = hamer[::subsample]

        # Run inference with logits
        with torch.no_grad():
            predictions, logits = self.model.inference_hamer(
                angles, hamer, window_size=window_size, subsample=subsample, return_logits=True
            )
            probs = torch.nn.functional.softmax(logits, dim=-1).cpu().numpy()

        # Upsample if needed
        if subsample > 1:
            probs = np.repeat(probs, subsample, axis=0)

        # Active probability (IN_SIGN + BEGIN)
        active_probs = probs[:, IN_SIGN_TOKEN] + probs[:, BEGIN_TOKEN]

        results = {}
        for threshold in thresholds:
            # Create segments based on threshold
            segments = self._probs_to_segments(
                active_probs, threshold, fps, min_segment_duration, probs
            )
            results[threshold] = segments

        return results

    def _probs_to_segments(
        self,
        active_probs: np.ndarray,
        threshold: float,
        fps: float,
        min_duration: float,
        all_probs: np.ndarray | None = None,
    ) -> SegmentList:
        """
        Convert probability array to segments using threshold.

        Args:
            active_probs: Per-frame active class probability (T,)
            threshold: Probability threshold for active regions
            fps: Video frame rate
            min_duration: Minimum segment duration
            all_probs: Full probability array for confidence computation

        Returns:
            SegmentList with segments
        """
        segments = []
        active_mask = active_probs >= threshold

        if len(active_mask) == 0:
            return SegmentList([])

        # Find boundaries
        changes = np.diff(active_mask.astype(int))
        starts = np.where(changes == 1)[0] + 1
        ends = np.where(changes == -1)[0] + 1

        # Handle edge cases
        if active_mask[0]:
            starts = np.concatenate([[0], starts])
        if active_mask[-1]:
            ends = np.concatenate([ends, [len(active_mask)]])

        for start_frame, end_frame in zip(starts, ends):
            start_sec = start_frame / fps
            end_sec = end_frame / fps

            if end_sec - start_sec >= min_duration:
                # Compute confidence as mean active probability in segment
                confidence = float(np.mean(active_probs[start_frame:end_frame]))

                segments.append(
                    Segment(
                        start=start_sec,
                        end=end_sec,
                        label=None,
                        tier="Sign",
                        confidence=confidence,
                    )
                )

        return SegmentList(segments)

    def _compute_boundary_uncertainties(
        self,
        segments: SegmentList,
        frame_probs: np.ndarray,
        fps: float,
        window_frames: int = 5,
    ) -> list[dict]:
        """
        Compute uncertainty estimates at segment boundaries.

        Args:
            segments: Detected segments
            frame_probs: Per-frame class probabilities (T, num_classes)
            fps: Video frame rate
            window_frames: Number of frames around boundary to analyze

        Returns:
            List of dicts with boundary uncertainty info for each segment
        """
        uncertainties = []
        total_frames = len(frame_probs)

        for seg in segments:
            start_frame = int(seg.start * fps)
            end_frame = int(seg.end * fps)

            # Analyze start boundary
            start_window_begin = max(0, start_frame - window_frames)
            start_window_end = min(total_frames, start_frame + window_frames)
            start_probs = frame_probs[start_window_begin:start_window_end]

            # Boundary uncertainty: variance of active probability around boundary
            if len(start_probs) > 0:
                start_active = start_probs[:, IN_SIGN_TOKEN] + start_probs[:, BEGIN_TOKEN]
                start_uncertainty = float(np.std(start_active))
            else:
                start_uncertainty = 0.0

            # Analyze end boundary
            end_window_begin = max(0, end_frame - window_frames)
            end_window_end = min(total_frames, end_frame + window_frames)
            end_probs = frame_probs[end_window_begin:end_window_end]

            if len(end_probs) > 0:
                end_active = end_probs[:, IN_SIGN_TOKEN] + end_probs[:, BEGIN_TOKEN]
                end_uncertainty = float(np.std(end_active))
            else:
                end_uncertainty = 0.0

            uncertainties.append(
                {
                    "segment_start": seg.start,
                    "segment_end": seg.end,
                    "start_uncertainty": start_uncertainty,
                    "end_uncertainty": end_uncertainty,
                    "mean_uncertainty": (start_uncertainty + end_uncertainty) / 2,
                }
            )

        return uncertainties

    def _predictions_to_segments(
        self,
        predictions: np.ndarray,
        fps: float,
        min_duration: float,
        frame_probs: np.ndarray | None = None,
    ) -> SegmentList:
        """
        Convert frame-wise predictions to segment list.

        Args:
            predictions: Frame-level class predictions (T,)
            fps: Video frame rate
            min_duration: Minimum segment duration in seconds
            frame_probs: Optional frame-level class probabilities (T, num_classes)

        Returns:
            SegmentList with detected segments and confidence scores
        """
        segments = []
        subsample = self.config.get("data", {}).get("subsample_pose", 2) if self.config else 2

        # Upsample predictions if subsampled
        if subsample > 1:
            predictions = np.repeat(predictions, subsample)
            if frame_probs is not None:
                frame_probs = np.repeat(frame_probs, subsample, axis=0)

        # Find contiguous active regions (class 1 or 2)
        active_mask = (predictions == IN_SIGN_TOKEN) | (predictions == BEGIN_TOKEN)

        # Handle empty predictions
        if len(active_mask) == 0:
            return SegmentList([])

        # Find boundaries
        changes = np.diff(active_mask.astype(int))
        starts = np.where(changes == 1)[0] + 1
        ends = np.where(changes == -1)[0] + 1

        # Handle edge cases
        if active_mask[0]:
            starts = np.concatenate([[0], starts])
        if active_mask[-1]:
            ends = np.concatenate([ends, [len(active_mask)]])

        # Create segments with confidence scores
        for start_frame, end_frame in zip(starts, ends):
            start_sec = start_frame / fps
            end_sec = end_frame / fps

            # Filter by minimum duration
            if end_sec - start_sec >= min_duration:
                # Compute segment confidence from frame probabilities
                confidence = None
                if frame_probs is not None:
                    # Get active class probabilities (IN_SIGN + BEGIN)
                    segment_probs = frame_probs[start_frame:end_frame]
                    # Mean of (P(IN_SIGN) + P(BEGIN)) for each frame in segment
                    active_probs = segment_probs[:, IN_SIGN_TOKEN] + segment_probs[:, BEGIN_TOKEN]
                    confidence = float(np.mean(active_probs))

                segments.append(
                    Segment(
                        start=start_sec,
                        end=end_sec,
                        label=None,
                        tier="Sign",
                        confidence=confidence,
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
        checkpoint_paths_to_check = [
            Path.home() / "Projects" / "SignSegmentor" / "checkpoints",
            Path.home() / ".vltk" / "weights" / "segmentor",
        ]

        # Check common checkpoint locations (skip ones we can't access)
        for checkpoint_dir in checkpoint_paths_to_check:
            try:
                if checkpoint_dir.exists():
                    ckpt_files = list(checkpoint_dir.glob("**/*.ckpt"))
                    if ckpt_files:
                        model_path = ckpt_files[0]
                        break
            except (PermissionError, OSError):
                # Skip paths we can't access
                continue

        if model_path is None:
            raise VLTKFileNotFoundError(
                "No model checkpoint found. Please specify model_path or download "
                "weights to ~/.vltk/weights/segmentor/"
            )

    segmenter = SignSegmenter(device=device)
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
) -> SegmentList:
    """
    Post-process segments by merging close segments and filtering.

    Args:
        segments: Input segments
        merge_threshold: Maximum gap to merge segments

    Returns:
        Processed SegmentList
    """
    if len(segments) == 0:
        return segments

    sorted_segs = list(segments.sorted())  # Convert to list for clear typing
    if not sorted_segs:
        return SegmentList([])

    merged: list[Segment] = []
    current: Segment = sorted_segs[0]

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
