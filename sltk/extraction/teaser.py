"""TEASER FLAME face parameter extraction wrapper.

TEASER (ICLR 2025) extracts FLAME 3D face parameters — jaw pose, expression,
shape, eyelid, head pose — from video via YOLOv8 face detection and a
multi-branch MobileNetV3 encoder.

Usage::

    from sltk.extraction.teaser import TeaserExtractor, TeaserConfig

    config = TeaserConfig()  # auto-detects best device
    with TeaserExtractor(config) as ext:
        ext.load_model()
        result = ext.extract_from_video("video.mp4", "face.h5")
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sltk.data.core import PoseSequence
from sltk.exceptions import ConfigurationError
from sltk.extraction.base import (
    ExtractionConfig,
    ExtractionResult,
    PoseExtractor,
    get_video_info,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class TeaserConfig(ExtractionConfig):
    """TEASER-specific configuration.

    Attributes:
        checkpoint_path: Path to TEASER encoder checkpoint.  Auto-resolved
            from bundled weights / HF Hub if ``None``.
        input_image_size: Input resolution for the TEASER encoder in pixels.
            Must be 224 for the pretrained model.
        crop_scale: Factor by which the detected face bounding box is
            enlarged before cropping.  1.4 includes hairline and chin,
            improving FLAME fitting accuracy.
        img_batch_size: Cropped face images per encoder batch.  Reduce for
            GPUs with less than 8 GB VRAM.
        use_amp: Use automatic mixed precision (float16).
    """

    checkpoint_path: str | None = None

    input_image_size: int = 224
    crop_scale: float = 1.4
    img_batch_size: int = 32
    use_amp: bool = True

    def __post_init__(self) -> None:
        """Resolve device and bundled weights for any unset paths."""
        super().__post_init__()
        from sltk.extraction.weights import get_weight_path

        if self.checkpoint_path is None:
            bundled = get_weight_path("teaser_checkpoint")
            if bundled:
                self.checkpoint_path = str(bundled)

        # Ensure flame_assets (eyelid npy files, landmark embeddings) are
        # present alongside the checkpoint.  These live in the same HF model
        # group ("teaser") but are not checked by get_weight_path above when
        # the checkpoint already exists in cache.
        try:
            from sltk.weights.hub import MODEL_FILES, ensure_weights, get_cache_dir

            cache_dir = get_cache_dir()
            missing = [
                rel for rel in MODEL_FILES.get("teaser", []) if not (cache_dir / rel).exists()
            ]
            if missing:
                ensure_weights("teaser")
        except Exception:
            pass  # non-fatal: extraction will raise a clearer error if files are truly absent


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


class TeaserExtractor(PoseExtractor):
    """TEASER face parameter extractor.

    Extracts FLAME parameters (jaw, expression, shape, eyelid) plus
    head pose and camera from video frames.
    """

    def __init__(self, config: TeaserConfig | None = None) -> None:
        super().__init__(config or TeaserConfig())
        self.config: TeaserConfig = self.config
        self._processor: Any = None

    @property
    def name(self) -> str:
        return "teaser"

    @property
    def output_format(self) -> str:
        return "flame"

    # -------------------------------------------------------------------
    # Model loading
    # -------------------------------------------------------------------

    def load_model(self, **kwargs: Any) -> None:
        """Load MediaPipe face detector and TeaserEncoder.

        The TEASER encoder checkpoint (~360 MB) is auto-downloaded from
        HuggingFace Hub on first use.  Face detection uses MediaPipe
        FaceLandmarker (auto-downloaded), matching the original TEASER
        implementation.
        """
        checkpoint_path = kwargs.get("checkpoint_path", self.config.checkpoint_path)

        if checkpoint_path is None:
            raise ConfigurationError(
                "TEASER checkpoint not found. Weights should auto-download "
                "from HuggingFace Hub. Set SLTK_AUTO_DOWNLOAD=1 to skip "
                "the prompt, or set SLTK_TEASER_CHECKPOINT=/path/to/Teaser.pt"
            )

        try:
            from sltk.extraction.teaser_deps import (
                TeaserProcessorConfig,
                TeaserProcessorOptimized,
            )
        except ImportError as e:
            raise ImportError(
                f"TEASER processor not found. This is an internal error. "
                f"Please reinstall SLTK: pip install -e '.[all]'. Error: {e}"
            )

        import torch

        proc_config = TeaserProcessorConfig(
            checkpoint_path=checkpoint_path,
            input_image_size=self.config.input_image_size,
            crop_scale=self.config.crop_scale,
            detection_confidence=self.config.confidence_threshold,
            use_amp=self.config.use_amp,
        )
        device = torch.device(self.config.device)
        self._processor = TeaserProcessorOptimized(proc_config, device)
        self._initialized = True

    # -------------------------------------------------------------------
    # Video extraction
    # -------------------------------------------------------------------

    def extract_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> ExtractionResult:
        """Extract FLAME face parameters from video.

        Args:
            video_path: Path to input video.
            output_path: Optional H5 output path.
            start_frame: First frame to process (inclusive, 0-based).
            end_frame: Last frame to process (exclusive).  ``None`` = end of video.

        Returns:
            ExtractionResult with FLAME parameters.
        """
        if not self._initialized:
            self.load_model()

        video_path = Path(video_path)
        info = get_video_info(video_path)

        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return ExtractionResult(
                    errors=[f"Cannot open video: {video_path}"],
                    fps=info.get("fps", 25.0),
                )

            from tqdm import tqdm

            frame_end = (
                info["num_frames"] if end_frame is None else min(end_frame, info["num_frames"])
            )
            total_frames = frame_end - start_frame

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            batch_size = self.config.img_batch_size

            # Accumulate results across batches
            all_results: list[dict[str, Any]] = []
            n_batches = (total_frames + batch_size - 1) // batch_size

            # Ensure the VideoCapture is always released, even if inference raises
            # (e.g. OOM / shape error) inside the loop below.
            try:
                pbar = tqdm(
                    range(0, total_frames, batch_size), total=n_batches, desc="TEASER inference"
                )
                for batch_start in pbar:
                    batch_frames: list[np.ndarray] = []
                    batch_indices: list[int] = []

                    for idx in range(batch_start, min(batch_start + batch_size, total_frames)):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        batch_frames.append(frame)  # BGR uint8
                        batch_indices.append(idx)  # 0-based within subset

                    if not batch_frames:
                        break

                    pbar.set_postfix(frames=f"{batch_start + len(batch_frames)}/{total_frames}")
                    batch_result = self._processor.process_frames(batch_frames, batch_indices)
                    all_results.append(batch_result)
            finally:
                cap.release()

            # Merge batches
            merged = self._merge_batch_results(all_results, total_frames)
            poses = self._results_to_poses(merged, info["fps"], total_frames)

            info["num_frames"] = total_frames
            info["start_frame"] = start_frame

            result = ExtractionResult(
                poses=poses,
                num_frames=total_frames,
                num_detections=merged.get("num_detections", 0),
                fps=info["fps"],
                metadata={
                    "source_video": str(video_path),
                    "video_info": info,
                    "extractor": self.name,
                },
            )

            if output_path is not None:
                self._save_teaser_results(merged, output_path, info, video_path)

            return result

        except Exception as e:
            logger.exception("TEASER extraction failed")
            return ExtractionResult(
                errors=[str(e)],
                fps=info.get("fps", 25.0),
            )

    # -------------------------------------------------------------------
    # Frame extraction
    # -------------------------------------------------------------------

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract from numpy frames.

        Args:
            frames: ``(T, H, W, 3)`` uint8 RGB array.
            fps: Frame rate.

        Returns:
            ExtractionResult with FLAME parameters.
        """
        if not self._initialized:
            self.load_model()

        import cv2

        # Convert RGB → BGR for YOLO
        bgr_frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames]
        indices = list(range(len(frames)))

        results = self._processor.process_frames(bgr_frames, indices)
        poses = self._results_to_poses(results, fps, len(frames))

        return ExtractionResult(
            poses=poses,
            num_frames=len(frames),
            num_detections=results.get("num_detections", 0),
            fps=fps,
        )

    # -------------------------------------------------------------------
    # Merge / convert / save helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _merge_batch_results(
        batch_results: list[dict[str, Any]],
        total_frames: int,
    ) -> dict[str, Any]:
        """Merge results from multiple batches into one dict."""
        if len(batch_results) == 0:
            return {
                "flame": {
                    "jaw_pose": np.zeros((0, 3), dtype=np.float32),
                    "expression": np.zeros((0, 50), dtype=np.float32),
                    "eyelid_params": np.zeros((0, 2), dtype=np.float32),
                    "shape": np.zeros((0, 300), dtype=np.float32),
                },
                "pose_params": np.zeros((0, 3), dtype=np.float16),
                "cam": np.zeros((0, 3), dtype=np.float16),
                "boxes": np.zeros((0, 4), dtype=np.float16),
                "boxes_scores": np.zeros((0,), dtype=np.float16),
                "successful_frames": np.array([], dtype=np.int32),
                "frame_idx": np.zeros((total_frames, 2), dtype=np.int32),
                "num_detections": 0,
            }

        if len(batch_results) == 1:
            return batch_results[0]

        # Concatenate detection arrays
        flame_keys = ["jaw_pose", "expression", "eyelid_params", "shape"]
        flat_keys = ["pose_params", "cam", "boxes", "boxes_scores", "successful_frames"]

        merged_flame: dict[str, np.ndarray] = {}
        for k in flame_keys:
            merged_flame[k] = np.concatenate([r["flame"][k] for r in batch_results], axis=0)

        merged: dict[str, Any] = {"flame": merged_flame}
        for k in flat_keys:
            merged[k] = np.concatenate([r[k] for r in batch_results], axis=0)

        # Rebuild frame_idx from successful_frames, preserving multi-face counts.
        # successful_frames is sorted and may repeat the same fid for multi-face
        # frames (e.g. [5, 5, 10, 15] → frame 5 has 2 detections starting at 0).
        frame_idx = np.zeros((total_frames, 2), dtype=np.int32)
        sf = merged["successful_frames"]
        i = 0
        while i < len(sf):
            fid = int(sf[i])
            start = i
            while i < len(sf) and sf[i] == fid:
                i += 1
            if 0 <= fid < total_frames:
                frame_idx[fid] = [start, i - start]
        merged["frame_idx"] = frame_idx
        merged["num_detections"] = len(merged["successful_frames"])

        return merged

    def _results_to_poses(
        self,
        results: dict[str, Any],
        fps: float,
        num_frames: int,
    ) -> PoseSequence:
        """Convert TEASER results to a PoseSequence for API compatibility.

        We pack the FLAME parameters into a ``(T, K, 1)`` array where ``K``
        is the total parameter dimension (3+50+2+300+3+3 = 361).
        """
        flame = results["flame"]
        M = len(results["successful_frames"])

        if M == 0:
            data = np.zeros((num_frames, 361, 1), dtype=np.float32)
            confidence = np.zeros((num_frames, 361), dtype=np.float32)
        else:
            # Concatenate all params per detection
            params = np.concatenate(
                [
                    flame["jaw_pose"],  # (M, 3)
                    flame["expression"],  # (M, 50)
                    flame["eyelid_params"],  # (M, 2)
                    flame["shape"],  # (M, 300)
                    results["pose_params"].astype(np.float32),  # (M, 3)
                    results["cam"].astype(np.float32),  # (M, 3)
                ],
                axis=1,
            )  # (M, 361)

            # Dense array (T, 361, 1)
            data = np.zeros((num_frames, 361, 1), dtype=np.float32)
            confidence = np.zeros((num_frames, 361), dtype=np.float32)

            frame_idx = results["frame_idx"]
            for frame in range(num_frames):
                if frame < len(frame_idx):
                    start, count = frame_idx[frame]
                    if count > 0 and start < M:
                        data[frame, :, 0] = params[start]
                        confidence[frame] = 1.0

        return PoseSequence(
            data=data,
            fps=fps,
            format="flame",
            confidence=confidence,
            metadata={
                "num_params": 361,
                "param_layout": {
                    "jaw_pose": (0, 3),
                    "expression": (3, 53),
                    "eyelid_params": (53, 55),
                    "shape": (55, 355),
                    "pose_params": (355, 358),
                    "cam": (358, 361),
                },
                "num_detections": M,
            },
        )

    def _get_compression_kwargs(self, compress: bool) -> dict[str, Any]:
        """Get HDF5 compression kwargs."""
        if not compress:
            return {}
        try:
            import hdf5plugin

            lz4_filter = hdf5plugin.LZ4()
            return {
                "compression": lz4_filter.filter_id,
                "compression_opts": lz4_filter.filter_options,
            }
        except (ImportError, AttributeError):
            return {"compression": "gzip", "compression_opts": 4}

    def _save_teaser_results(
        self,
        results: dict[str, Any],
        output_path: str | Path,
        video_info: dict[str, Any],
        video_path: str | Path | None = None,
    ) -> None:
        """Save TEASER results in the canonical dense detection schema."""
        from sltk.io.detections import DetectionSequence

        attrs = {
            "extractor": self.name,
            "fps": video_info["fps"],
            "num_frames": video_info["num_frames"],
        }
        extra_attrs: dict[str, Any] = {}
        if "width" in video_info and "height" in video_info:
            h, w = video_info["height"], video_info["width"]
            attrs["resolution"] = (h, w)
            extra_attrs["is_horizontal"] = bool(w > h)
        if video_path is not None:
            extra_attrs["video_path"] = Path(video_path).name
        if video_info.get("start_frame", 0) > 0:
            extra_attrs["video_start_frame"] = int(video_info["start_frame"])
        DetectionSequence.from_extractor_results(results, attrs).save(
            Path(output_path), compress=self.config.compress, extra_attrs=extra_attrs
        )

    # -------------------------------------------------------------------
    # Cleanup
    # -------------------------------------------------------------------

    def close(self) -> None:
        """Release GPU resources."""
        if hasattr(self, "_processor") and self._processor is not None:
            try:
                import torch

                if hasattr(self._processor, "model") and self._processor.model is not None:
                    self._processor.model.cpu()
                if hasattr(self._processor, "detector") and self._processor.detector is not None:
                    det = self._processor.detector
                    self._processor.detector = None  # prevent __del__ retry
                    try:
                        det.close()
                    except Exception:
                        pass  # may fail if C runtime already torn down

                del self._processor
                self._processor = None

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except ImportError:
                del self._processor
                self._processor = None
            except Exception:
                self._processor = None
        self._initialized = False

    def __enter__(self) -> TeaserExtractor:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit — release resources."""
        self.close()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def extract_teaser(
    video_path: str | Path,
    output_path: str | Path | None = None,
    device: str = "auto",
) -> ExtractionResult:
    """Quick extraction using TEASER.

    Args:
        video_path: Input video path.
        output_path: Optional output H5 path.
        device: Torch device string.

    Returns:
        ExtractionResult with FLAME face parameters.
    """
    config = TeaserConfig(device=device)
    with TeaserExtractor(config) as extractor:
        extractor.load_model()
        return extractor.extract_from_video(video_path, output_path)
