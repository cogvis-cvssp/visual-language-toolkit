"""
WiLoR (Wrist-Led Hand Reconstruction) pose extraction wrapper.

WiLoR provides accurate 3D hand pose estimation with MANO parameters.
This wrapper integrates with the signmunculusisambard pipeline for
GPU-accelerated extraction.

Note: WiLoR requires specific model checkpoints and dependencies.
See: https://github.com/warmshao/WiLoR

Usage:
    from sltk.extraction.wilor import WiLoRExtractor

    extractor = WiLoRExtractor()
    extractor.load_model()  # auto-downloads weights from HF Hub on first use
    result = extractor.extract_from_video("video.mp4", "video_wilor.h5")
    extractor.close()
"""

from __future__ import annotations

# Note: MANO model files should be pre-converted to remove chumpy dependencies
# See scripts in sltk/extraction/wilor_deps/ for conversion if needed
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from sltk.data.core import PoseSequence
from sltk.exceptions import ConfigurationError
from sltk.extraction.base import (
    ExtractionConfig,
    ExtractionResult,
    PoseExtractor,
    get_video_info,
)


@dataclass
class WiLoRConfig(ExtractionConfig):
    """WiLoR-specific configuration.

    Attributes:
        checkpoint_path: Path to WiLoR model checkpoint (``.ckpt``).
            Auto-resolved from bundled weights / HF Hub if ``None``.
        config_path: Path to WiLoR model YAML configuration.
            Auto-resolved if ``None``.
        detector_path: Path to YOLO hand detector (``.pt``).
            Auto-resolved if ``None``.
        rescale_factor: Factor by which detected hand bounding boxes are
            enlarged before cropping for pose estimation.  A value of 2.0
            means the crop is 2x the detected bbox; values below 1.5 may
            clip fingers.
        detection_confidence: Minimum YOLO confidence for hand bounding
            boxes.  Lower values find more hands but increase false positives.
        img_batch_size: Video frames uploaded to the GPU per sub-batch.
            128 uses ~8 GB VRAM on a 24 GB GPU at ~1080p.  Peak VRAM scales
            with frame resolution, so reduce this for 4K clips or smaller GPUs.
        det_batch_size: Hand detections preprocessed and run through WiLoR per
            batch.  Preprocessing gathers a full-resolution frame per detection,
            so this bounds peak VRAM on dense/high-res clips — lower it (e.g. 64)
            if you hit CUDA out-of-memory during inference.
        max_truncation: Maximum number of video frames decoded into CPU memory
            at once.  The video is processed in chunks of this size so peak host
            memory stays bounded regardless of clip length; each chunk is then
            fed to the GPU in ``img_batch_size`` sub-batches.
        use_compile: Use ``torch.compile()`` with ``mode="max-autotune"``.
            ~20% throughput improvement after ~60 s compilation on first call.
        use_amp: Use automatic mixed precision (float16).
    """

    checkpoint_path: str | None = None
    config_path: str | None = None
    detector_path: str | None = None

    rescale_factor: float = 2.5
    detection_confidence: float = 0.3
    img_batch_size: int = 128
    det_batch_size: int = 256
    max_truncation: int = 1000

    use_compile: bool = False
    use_amp: bool = True

    def __post_init__(self):
        """Resolve device and bundled weights for any unset paths."""
        super().__post_init__()
        from sltk.extraction.weights import get_weight_path

        if self.checkpoint_path is None:
            bundled = get_weight_path("wilor_checkpoint")
            if bundled:
                self.checkpoint_path = str(bundled)

        # If checkpoint path is provided, try to derive other paths from the same directory
        # This handles the case where user provides a custom checkpoint location
        checkpoint_dir = None
        if self.checkpoint_path:
            checkpoint_dir = Path(self.checkpoint_path).parent

        if self.detector_path is None:
            bundled = get_weight_path("wilor_detector")
            if bundled:
                self.detector_path = str(bundled)
            elif checkpoint_dir:
                # Try to find detector in the same directory as checkpoint
                candidate = checkpoint_dir / "detector.pt"
                if candidate.exists():
                    self.detector_path = str(candidate)

        if self.config_path is None:
            bundled = get_weight_path("wilor_config")
            if bundled:
                self.config_path = str(bundled)
            elif checkpoint_dir:
                # Try to find config in the same directory as checkpoint
                candidate = checkpoint_dir / "model_config.yaml"
                if candidate.exists():
                    self.config_path = str(candidate)

        # Ensure the non-gated MANO extras (mean params + selected hand vertices)
        # are present. These resolve independently of the checkpoint so they
        # still auto-download when wilor_final.ckpt is already cached (older
        # caches predate these files being added to the wilor group). WiLoR's
        # vendored load_wilor() derives the actual paths from the cache dir, so
        # we only need the side effect of fetching them into the cache. A
        # user-set SLTK_MANO_DIR is assumed to already contain them.
        if not os.environ.get("SLTK_MANO_DIR"):
            for _extra in ("wilor_mean_params", "wilor_selected_hand_ver"):
                get_weight_path(_extra)


class WiLoRExtractor(PoseExtractor):
    """
    WiLoR hand pose extractor.

    Extracts 21 3D hand keypoints per hand with MANO parameters.
    Uses YOLO for hand detection and WiLoR for pose estimation.
    """

    def __init__(self, config: WiLoRConfig | None = None):
        super().__init__(config or WiLoRConfig())
        self.config: WiLoRConfig = self.config
        self._processor: Any = None

    @property
    def name(self) -> str:
        return "wilor"

    @property
    def output_format(self) -> str:
        return "wilor"

    def load_model(self, **kwargs) -> None:
        """
        Load WiLoR model.

        Requires the signmunculusisambard WiLoR processor.
        """
        checkpoint = kwargs.get("checkpoint_path", self.config.checkpoint_path)
        config = kwargs.get("config_path", self.config.config_path)
        detector = kwargs.get("detector_path", self.config.detector_path)

        if checkpoint is None:
            raise ConfigurationError(
                "WiLoR checkpoint_path required. "
                "Set via WiLoRConfig or load_model(checkpoint_path=...)"
            )

        # Import from local wilor_deps
        try:
            import inspect
            import sys

            # inspect.getargspec was removed in Python 3.12; patch it before
            # any chumpy import so the real package can load on modern Python.
            if not hasattr(inspect, "getargspec"):
                from collections import namedtuple as _nt

                _ArgSpec = _nt("_ArgSpec", ["args", "varargs", "keywords", "defaults"])

                def _getargspec(func):
                    s = inspect.getfullargspec(func)
                    return _ArgSpec(s.args, s.varargs, s.varkw, s.defaults)

                inspect.getargspec = _getargspec  # type: ignore[attr-defined]

            # wilor_deps/__init__.py registers a chumpy stub so smplx can
            # unpickle MANO model files on Python 3.12+ (where the real chumpy
            # fails due to removed inspect.getargspec).  But load_model() adds
            # the directory to sys.path and imports wilor_processor directly,
            # so __init__.py is never executed.  Register the stub here before
            # smplx tries to load the MANO pkl.
            if "chumpy" not in sys.modules:
                try:
                    import chumpy  # noqa: F401
                except (ImportError, AttributeError):
                    from sltk.extraction.wilor_deps import chumpy_stub

                    sys.modules["chumpy"] = chumpy_stub

            wilor_deps_path = Path(__file__).parent / "wilor_deps"
            if str(wilor_deps_path) not in sys.path:
                sys.path.insert(0, str(wilor_deps_path))

            from wilor_processor import WiLORConfig, WiLORProcessorOptimized
        except ImportError as e:
            raise ImportError(
                f"WiLoR processor not found: {e}. "
                "Ensure wilor_deps is present in sltk/extraction/"
            )

        # Create processor config, propagating all relevant settings
        wilor_config = WiLORConfig(
            checkpoint_path=checkpoint,
            cfg_path=config,
            detector_path=detector,
            rescale_factor=self.config.rescale_factor,
            detection_confidence=self.config.detection_confidence,
            img_batch_size=self.config.img_batch_size,
            det_batch_size=self.config.det_batch_size,
            use_compile=self.config.use_compile,
            use_amp=self.config.use_amp,
        )

        # Initialize processor
        import torch

        device = torch.device(self.config.device)
        self._processor = WiLORProcessorOptimized(wilor_config, device)
        self._initialized = True

    def extract_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> ExtractionResult:
        """Extract hand poses from video using GPU pipeline.

        Processes frames in batches of ``img_batch_size`` to stay within GPU
        memory on consumer cards (e.g. RTX 3090 with 24 GB).

        Args:
            video_path: Path to the input video file.
            output_path: If provided, saves raw WiLoR results to this H5 file.
                No file is written when this is None (the default).
            start_frame: First frame to process (inclusive, 0-based).
            end_frame: Last frame to process (exclusive).  ``None`` = end of video.

        Returns:
            ExtractionResult containing hand poses and metadata.
        """
        if not self._initialized:
            self.load_model()

        video_path = Path(video_path)
        info = get_video_info(video_path)

        try:
            import torch
            from tqdm import tqdm

            from sltk.extraction.base import decode_video_frames, get_frame_count

            # Decode with decord (same backend as NLF/RTMPose) so frame indices
            # stay aligned across modalities for the per-frame SMPLFX fusion.
            # Rather than reading the whole clip into host memory, decode it in
            # chunks of ``max_truncation`` frames so peak CPU memory is bounded
            # regardless of clip length.
            total_frames = get_frame_count(video_path)
            if end_frame is not None:
                total_frames = min(total_frames, end_frame)
            n_to_process = max(0, total_frames - start_frame)

            chunk_size = self.config.max_truncation
            img_batch = self.config.img_batch_size

            # Accumulate results across chunks
            all_results: list[dict] = []
            # ``processed`` is the running 0-based offset within the decoded
            # subset; process_frames adds it as base_frame_idx so merged img_idx
            # span [0, processed) and align with the dense (T, ...) layout.
            processed = 0

            pbar = tqdm(total=n_to_process, desc="WiLoR inference")
            for chunk_start in range(start_frame, start_frame + n_to_process, chunk_size):
                chunk_end = min(chunk_start + chunk_size, start_frame + n_to_process)
                # Silence the per-chunk decode bar; the outer pbar below is the
                # single source of progress for the whole clip.
                chunk_np = decode_video_frames(
                    video_path,
                    start_frame=chunk_start,
                    end_frame=chunk_end,
                    show_progress=False,
                )
                n_chunk = len(chunk_np)
                if n_chunk == 0:
                    break

                # Feed the chunk to the GPU in img_batch_size sub-batches to keep
                # the number of decoded frames resident on the GPU bounded.
                for b in range(0, n_chunk, img_batch):
                    e = min(b + img_batch, n_chunk)
                    chunk_gpu = torch.from_numpy(chunk_np[b:e]).to(self.config.device)

                    batch_result = self._processor.process_frames(
                        chunk_gpu,
                        base_frame_idx=processed + b,
                    )

                    # Free GPU memory immediately
                    del chunk_gpu
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    if batch_result is not None:
                        all_results.append(batch_result)

                    # Advance per GPU sub-batch so the bar moves smoothly rather
                    # than jumping once per decoded chunk.
                    pbar.update(e - b)

                processed += n_chunk
                del chunk_np
            pbar.close()

            # The decoded length is authoritative; CAP_PROP_FRAME_COUNT (in
            # info["num_frames"]) can disagree for re-encoded clips.
            info["num_frames"] = processed

            # Merge chunk results
            results = self._merge_batch_results(all_results)

            # Convert to PoseSequence
            poses = self._results_to_poses(results, info["fps"], info["num_frames"])

            num_detections = int(results.get("num_detections", 0))
            errors: list[str] = []
            if num_detections == 0:
                msg = (
                    f"WiLoR detected 0 hands across all {info['num_frames']} frames of "
                    f"{Path(video_path).name}. Downstream segmentation will be empty. "
                    "Likely causes: (a) no person/hands visible in the video, "
                    "(b) detector weights failed to load, "
                    "(c) detection_confidence too high, "
                    "(d) device mismatch (model on wrong GPU)."
                )
                logger.warning(msg)
                errors.append(msg)

            info["start_frame"] = start_frame

            result = ExtractionResult(
                poses=poses,
                num_frames=info["num_frames"],
                num_detections=num_detections,
                fps=info["fps"],
                metadata={
                    "source_video": str(video_path),
                    "video_info": info,
                    "extractor": self.name,
                },
                errors=errors,
            )

            if output_path is not None:
                self._save_wilor_results(results, output_path, info, video_path)

            return result

        except Exception as e:
            logger.exception("%s extraction failed", self.name)
            return ExtractionResult(
                errors=[str(e)],
                fps=info.get("fps", 25.0),
            )

    @staticmethod
    def _merge_batch_results(batch_results: list[dict]) -> dict:
        """Merge results from multiple frame batches into a single dict."""
        if not batch_results:
            # Emit the full schema with zero-length arrays so downstream
            # readers (segmentation, wilor_deps/utils.read_wilor_h5) see a
            # stable layout even when no hands were detected.
            return {
                "num_detections": 0,
                "right": np.empty((0,), dtype=bool),
                "img_idx": np.empty((0,), dtype=np.int32),
                "cam": np.empty((0, 3), dtype=np.float16),
                "mano": {
                    "global_orient": np.empty((0, 1, 3, 3), dtype=np.float16),
                    "hand_pose": np.empty((0, 15, 3, 3), dtype=np.float16),
                    "betas": np.empty((0, 10), dtype=np.float16),
                },
                "kpts_2d": np.empty((0, 21, 2), dtype=np.float32),
                "kpts_3d": np.empty((0, 21, 3), dtype=np.float16),
                "bboxes": np.empty((0, 2, 2), dtype=np.float32),
                "confidence": np.empty((0,), dtype=np.float32),
            }

        from sltk.extraction.base import merge_detection_results

        merged = merge_detection_results(batch_results)

        # Compute num_detections from merged arrays
        if "img_idx" in merged:
            merged["num_detections"] = len(merged["img_idx"])
        return merged

    def _results_to_poses(
        self,
        results: dict[str, Any],
        fps: float,
        num_frames: int,
    ) -> PoseSequence:
        """Convert WiLoR results to PoseSequence.

        The processor returns flat per-detection arrays with ``img_idx``
        indicating which frame each detection belongs to.  We convert
        these into a dense ``(T, 42, 3)`` array (21 left + 21 right).
        """
        kpts_3d = results.get("kpts_3d", np.empty((0, 21, 3)))
        img_idx = results.get("img_idx", np.empty((0,), dtype=np.int32))
        right = results.get("right", np.empty((0,), dtype=bool))

        # Dense arrays: (T, 42, 3) for left_hand[0:21] + right_hand[21:42]
        data = np.zeros((num_frames, 42, 3), dtype=np.float32)
        confidence = np.zeros((num_frames, 42), dtype=np.float32)

        # Fill in detected poses using per-detection img_idx
        for det_idx in range(len(img_idx)):
            frame = int(img_idx[det_idx])
            if 0 <= frame < num_frames and det_idx < len(kpts_3d):
                is_right = bool(right[det_idx]) if det_idx < len(right) else True
                offset = 21 if is_right else 0
                data[frame, offset : offset + 21] = kpts_3d[det_idx]
                confidence[frame, offset : offset + 21] = 1.0

        return PoseSequence(
            data=data,
            fps=fps,
            format="wilor",
            confidence=confidence,
            metadata={
                "num_keypoints": 21,
                "keypoint_order": ["left_hand", "right_hand"],
                "sparse_results": {
                    "num_detections": len(kpts_3d),
                },
            },
        )

    def _get_compression_kwargs(self, compress: bool) -> dict:
        """Get HDF5 compression kwargs compatible with h5py.create_dataset."""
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
            # Fallback to gzip if hdf5plugin not available
            return {"compression": "gzip", "compression_opts": 4}

    def _save_wilor_results(
        self,
        results: dict[str, Any],
        output_path: str | Path,
        video_info: dict[str, Any],
        video_path: str | Path | None = None,
    ) -> None:
        """Save WiLoR results in the canonical dense detection schema."""
        from sltk.io.detections import DetectionSequence

        h, w = video_info["height"], video_info["width"]
        attrs = {
            "extractor": self.name,
            "fps": video_info["fps"],
            "num_frames": video_info["num_frames"],
            "resolution": (h, w),
        }
        extra_attrs: dict[str, Any] = {"is_horizontal": bool(w > h)}
        if video_path is not None:
            extra_attrs["video_path"] = Path(video_path).name
        if video_info.get("start_frame", 0) > 0:
            extra_attrs["video_start_frame"] = int(video_info["start_frame"])
        DetectionSequence.from_extractor_results(results, attrs).save(
            Path(output_path), compress=self.config.compress, extra_attrs=extra_attrs
        )

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract hand poses from numpy frames.

        Args:
            frames: ``(T, H, W, 3)`` uint8 RGB array of video frames.
            fps: Frame rate for the output PoseSequence.

        Returns:
            ExtractionResult with 21 3D hand keypoints per detected hand.
        """
        if not self._initialized:
            self.load_model()

        import torch

        frames_tensor = torch.from_numpy(frames).to(self.config.device)

        results = self._processor.process_frames(frames_tensor, base_frame_idx=0)
        # process_frames returns None when no hands are detected. Normalize to
        # the zero-length schema so the no-detection case is reported in the
        # ExtractionResult (num_detections=0) rather than raising AttributeError.
        if results is None:
            results = self._merge_batch_results([])
        poses = self._results_to_poses(results, fps, len(frames))

        return ExtractionResult(
            poses=poses,
            num_frames=len(frames),
            num_detections=results.get("num_detections", 0),
            fps=fps,
        )

    def close(self) -> None:
        """Release resources and GPU memory."""
        if hasattr(self, "_processor") and self._processor is not None:
            # Move model to CPU before deletion to free GPU memory
            try:
                import gc

                import torch

                # Try to move model components to CPU first
                if hasattr(self._processor, "model") and self._processor.model is not None:
                    self._processor.model.cpu()
                if hasattr(self._processor, "detector") and self._processor.detector is not None:
                    self._processor.detector.cpu()

                del self._processor
                self._processor = None

                # Force garbage collection
                gc.collect()

                # Synchronize and clear CUDA cache
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except ImportError:
                del self._processor
                self._processor = None
            except Exception:
                # If cleanup fails, still try to delete processor
                self._processor = None
        self._initialized = False

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - release resources."""
        self.close()
        return False


# Convenience function
def extract_wilor(
    video_path: str | Path,
    checkpoint_path: str,
    output_path: str | Path | None = None,
    detector_path: str | None = None,
) -> ExtractionResult:
    """
    Quick extraction using WiLoR.

    Args:
        video_path: Input video path
        checkpoint_path: Path to WiLoR checkpoint
        output_path: Optional output H5 path
        detector_path: Optional path to YOLO hand detector

    Returns:
        ExtractionResult with hand poses
    """
    config = WiLoRConfig(
        checkpoint_path=checkpoint_path,
        detector_path=detector_path,
    )
    with WiLoRExtractor(config) as extractor:
        return extractor.extract_from_video(video_path, output_path)
