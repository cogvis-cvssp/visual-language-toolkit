"""NLF (Neural Lifting Field) SMPLX pose extraction wrapper.

NLF provides full-body SMPLX parameters including body, hands, and face.
Model weights are auto-downloaded from HF Hub on first use.

Usage::

    from sltk.extraction.nlf import NLFExtractor

    with NLFExtractor() as extractor:
        extractor.load_model()
        result = extractor.extract_from_video("video.mp4", "body.h5")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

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
class NLFConfig(ExtractionConfig):
    """NLF-specific configuration.

    Attributes:
        model_path: Path to NLF TorchScript model.  Auto-resolved from
            bundled weights / HF Hub if ``None``.
        smplx_path: Path to SMPLX neutral body model (``.npz``).
            Auto-resolved if ``None``.
        detector_path: Path to YOLOv8 person detector.  Auto-resolved if
            ``None``.
        fov: Camera field of view in **degrees**.  Used to construct the
            perspective projection matrix for the NLF model.
        num_betas: Number of SMPLX body-shape coefficients.
        img_batch_size: Cropped person images per NLF inference batch.
            Reduce if running out of GPU memory.
        det_batch_size: Frames per YOLO detection batch.
        max_truncation: Maximum number of video frames decoded and processed at
            once.  The video is handled in chunks of this size so peak host/GPU
            memory stays bounded regardless of clip length.
        detection_confidence: Minimum YOLO confidence for person bounding
            boxes.
        use_amp: Use automatic mixed precision (float16) for faster inference.
        use_gpu_decode: Use decord GPU video decoding.  Falls back to CPU
            OpenCV if unavailable.
    """

    # Model paths
    model_path: str | None = None
    smplx_path: str | None = None
    detector_path: str | None = None

    # Processing parameters
    detection_confidence: float = 0.05
    img_batch_size: int = 64
    det_batch_size: int = 64
    max_truncation: int = 1000

    # SMPLX parameters
    num_betas: int = 10
    fov: float = 60.0

    # GPU acceleration
    use_amp: bool = True
    use_gpu_decode: bool = True

    def __post_init__(self):
        """Resolve device and bundled weights for any unset paths."""
        super().__post_init__()
        from sltk.extraction.weights import get_weight_path

        # Resolve model path
        if self.model_path is None:
            bundled = get_weight_path("nlf_model")
            if bundled:
                self.model_path = str(bundled)

        # Resolve SMPLX path — checks SLTK_SMPLX_MODEL and SLTK_NLF_SMPLX env vars
        if self.smplx_path is None:
            bundled = get_weight_path("smplx_model") or get_weight_path("nlf_smplx")
            if bundled:
                self.smplx_path = str(bundled)

        # Resolve detector path
        if self.detector_path is None:
            bundled = get_weight_path("nlf_detector")
            if bundled:
                self.detector_path = str(bundled)


class NLFExtractor(PoseExtractor):
    """
    NLF full-body pose extractor.

    Extracts 55 SMPLX keypoints (body + hands + face) with full
    SMPLX parameters including shape and pose.
    """

    def __init__(self, config: NLFConfig | None = None):
        super().__init__(config or NLFConfig())
        self.config: NLFConfig = self.config
        self._processor: Any = None

    @property
    def name(self) -> str:
        return "nlf"

    @property
    def output_format(self) -> str:
        return "smplx"

    def load_model(self, **kwargs) -> None:
        """
        Load NLF model.

        Requires the signmunculusisambard NLF processor.
        """
        model_path = kwargs.get("model_path", self.config.model_path)
        smplx_path = kwargs.get("smplx_path", self.config.smplx_path)
        detector_path = kwargs.get("detector_path", self.config.detector_path)

        if model_path is None:
            raise ConfigurationError(
                "NLF model_path required. Set via NLFConfig or load_model(model_path=...)"
            )

        # Import from bundled nlf_deps (no external dependencies)
        try:
            from sltk.extraction.nlf_deps import (
                NLFProcessorConfig,
                NLFProcessorOptimized,
            )
        except ImportError as e:
            raise ImportError(
                f"NLF processor not found. This is an internal error. "
                f"Please reinstall SLTK: pip install -e '.[all]'. Error: {e}"
            )

        # Create processor config (use bundled field names)
        nlf_config = NLFProcessorConfig(
            nlf_model_path=model_path,
            smplx_model_path=smplx_path if smplx_path else "models/SMPLX_NEUTRAL.npz",
            yolo_model_path=detector_path if detector_path else "pretrained_models/yolov8x.pt",
            detection_confidence=self.config.detection_confidence,
            img_batch_size=self.config.img_batch_size,
            det_batch_size=self.config.det_batch_size,
            use_amp=self.config.use_amp,
            fov=self.config.fov,
            num_betas=self.config.num_betas,
        )

        # Initialize processor
        import torch

        device = torch.device(self.config.device)
        self._processor = NLFProcessorOptimized(nlf_config, device)
        self._initialized = True

    def extract_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> ExtractionResult:
        """Extract full-body SMPLX poses from video.

        Args:
            video_path: Path to input video file.
            output_path: If provided, saves results to this H5 file.
                No file is written when ``None`` (the default).
            start_frame: First frame to process (inclusive, 0-based).
            end_frame: Last frame to process (exclusive).  ``None`` = end of video.

        Returns:
            ExtractionResult containing a PoseSequence with 55 SMPLX
            keypoints per frame.
        """
        if not self._initialized:
            self.load_model()

        video_path = Path(video_path)
        info = get_video_info(video_path)

        try:
            import torch
            from tqdm import tqdm

            from sltk.extraction.base import get_frame_count, merge_detection_results

            # Process the clip in chunks of ``max_truncation`` frames so peak
            # host/GPU memory stays bounded instead of decoding the whole video
            # up front.
            total_frames = get_frame_count(video_path)
            if end_frame is not None:
                total_frames = min(total_frames, end_frame)
            n_to_process = max(0, total_frames - start_frame)

            chunk_size = self.config.max_truncation
            all_results: list[dict] = []
            # ``processed`` is the running 0-based offset within the decoded
            # subset; process_frames adds it as base_frame_idx so merged img_idx
            # span [0, processed) and align with the dense (T, 55, 3) layout.
            processed = 0

            pbar = tqdm(total=n_to_process, desc="NLF inference")
            for chunk_start in range(start_frame, start_frame + n_to_process, chunk_size):
                chunk_end = min(chunk_start + chunk_size, start_frame + n_to_process)

                # Silence the per-chunk decode bar; the outer pbar is the single
                # source of progress for the whole clip.
                if self.config.use_gpu_decode:
                    frames = self._decode_video_gpu(
                        video_path,
                        start_frame=chunk_start,
                        end_frame=chunk_end,
                        show_progress=False,
                    )
                else:
                    from sltk.extraction.base import read_video_array

                    raw_frames = read_video_array(
                        video_path,
                        start_frame=chunk_start,
                        end_frame=chunk_end,
                        show_progress=False,
                    )
                    frames = torch.from_numpy(raw_frames).to(self.config.device)

                n_chunk = int(frames.shape[0])
                if n_chunk == 0:
                    break

                # Pass the clip-wide bar so it advances per inference batch
                # (smoothly) rather than jumping once per chunk.
                chunk_result = self._processor.process_frames(
                    frames, base_frame_idx=processed, progress=pbar
                )

                del frames
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if chunk_result is not None:
                    all_results.append(chunk_result)

                processed += n_chunk
            pbar.close()

            # The decoded length is authoritative for per-frame alignment;
            # CAP_PROP_FRAME_COUNT (info["num_frames"]) can disagree and would
            # mis-size the dense layout and the H5 ``num_frames`` attr that the
            # SMPLFX adapter scatters detections into.
            info["num_frames"] = processed

            # Merge chunk results
            results = merge_detection_results(all_results) if all_results else {}

            # Convert to PoseSequence
            poses = self._results_to_poses(results, info["fps"], info["num_frames"])

            info["start_frame"] = start_frame

            result = ExtractionResult(
                poses=poses,
                num_frames=info["num_frames"],
                num_detections=len(results.get("img_idx", [])),
                fps=info["fps"],
                metadata={
                    "source_video": str(video_path),
                    "video_info": info,
                    "extractor": self.name,
                },
            )

            if output_path is not None:
                self._save_nlf_results(results, output_path, info, video_path)

            return result

        except Exception as e:
            logger.exception("%s extraction failed", self.name)
            return ExtractionResult(
                errors=[str(e)],
                fps=info.get("fps", 25.0),
            )

    def _decode_video_gpu(
        self,
        video_path: Path,
        start_frame: int = 0,
        end_frame: int | None = None,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """Decode video using GPU acceleration (falls back to CPU on non-CUDA)."""
        from sltk.utils.device import is_cuda_device

        if not is_cuda_device(self.config.device):
            import torch

            from sltk.extraction.base import read_video_array

            frames = read_video_array(
                video_path,
                start_frame=start_frame,
                end_frame=end_frame,
                show_progress=show_progress,
            )
            return torch.from_numpy(frames).to(self.config.device)

        try:
            import decord

            decord.bridge.set_bridge("torch")

            device_id = 0
            if ":" in self.config.device:
                try:
                    device_id = int(self.config.device.split(":")[-1])
                except ValueError:
                    device_id = 0

            vr = decord.VideoReader(
                str(video_path),
                ctx=decord.gpu(device_id),
            )
            total = len(vr)
            frame_end = total if end_frame is None else min(end_frame, total)
            frames = vr.get_batch(range(start_frame, frame_end))
            return frames

        except Exception as e:
            import logging

            import torch

            logging.getLogger(__name__).warning(
                "GPU video decode failed, using CPU fallback: %s", e
            )

            from sltk.extraction.base import read_video_array

            frames = read_video_array(
                video_path,
                start_frame=start_frame,
                end_frame=end_frame,
                show_progress=show_progress,
            )
            return torch.from_numpy(frames).to(self.config.device)

    def _results_to_poses(
        self,
        results: dict[str, Any],
        fps: float,
        num_frames: int,
    ) -> PoseSequence:
        """Convert NLF results to PoseSequence.

        The processor returns flat per-detection arrays with ``img_idx``
        indicating which frame each detection belongs to.  We convert
        these into a dense ``(T, 55, 3)`` array (one person per frame).
        """
        joints3d = results.get("joints3d", np.empty((0, 55, 3)))
        img_idx = results.get("img_idx", np.empty((0,), dtype=np.int32))

        # Dense arrays: (T, 55, 3) for SMPLX joints
        data = np.zeros((num_frames, 55, 3), dtype=np.float32)
        confidence = np.zeros((num_frames, 55), dtype=np.float32)
        uncertainties = results.get("joint_uncertainties", None)

        # Fill in detected poses using per-detection img_idx.
        # Take the FIRST detection per frame: detections are iterated in order,
        # so we skip any frame that is already filled rather than letting later
        # detections overwrite it (multi-person clips would otherwise silently
        # select the last-encountered, arbitrary person).
        filled = np.zeros(num_frames, dtype=bool)
        for det_idx in range(len(img_idx)):
            frame = int(img_idx[det_idx])
            if 0 <= frame < num_frames and det_idx < len(joints3d) and not filled[frame]:
                filled[frame] = True
                data[frame] = joints3d[det_idx]
                if uncertainties is not None and det_idx < len(uncertainties):
                    confidence[frame] = 1.0 - np.clip(uncertainties[det_idx], 0, 1)
                else:
                    confidence[frame] = 1.0

        return PoseSequence(
            data=data,
            fps=fps,
            format="smplx",
            confidence=confidence,
            metadata={
                "num_keypoints": 55,
                "keypoint_format": "smplx_55",
                "sparse_results": {
                    "num_detections": len(joints3d),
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

    def _save_nlf_results(
        self,
        results: dict[str, Any],
        output_path: str | Path,
        video_info: dict[str, Any],
        video_path: str | Path | None = None,
    ) -> None:
        """Save NLF results in the canonical dense detection schema."""
        from sltk.io.detections import DetectionSequence

        attrs = {
            "extractor": self.name,
            "fps": video_info["fps"],
            "num_frames": video_info["num_frames"],
        }
        extra_attrs: dict[str, Any] = {"fov": self.config.fov}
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

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract SMPLX poses from numpy frames.

        Args:
            frames: ``(T, H, W, 3)`` uint8 RGB array of video frames.
            fps: Frame rate for the output PoseSequence.

        Returns:
            ExtractionResult with SMPLX keypoints.
        """
        if not self._initialized:
            self.load_model()

        import torch

        frames_tensor = torch.from_numpy(frames).to(self.config.device)

        results = self._processor.process_frames(frames_tensor, base_frame_idx=0)
        if results is None:
            results = {}
        poses = self._results_to_poses(results, fps, len(frames))

        return ExtractionResult(
            poses=poses,
            num_frames=len(frames),
            num_detections=len(results.get("img_idx", [])),
            fps=fps,
        )

    def get_smplx_params(
        self,
        video_path: str | Path,
    ) -> dict[str, np.ndarray]:
        """
        Extract full SMPLX parameters (not just keypoints).

        Returns:
            Dictionary with SMPLX parameters:
            - global_orient: (M, 3) root rotation
            - body_pose: (M, 63) body joint rotations
            - left_hand_pose: (M, 45) left hand rotations
            - right_hand_pose: (M, 45) right hand rotations
            - betas: (M, 10) shape parameters
            - trans: (M, 3) translation
        """
        if not self._initialized:
            self.load_model()

        import torch

        video_path = Path(video_path)
        if self.config.use_gpu_decode:
            frames = self._decode_video_gpu(video_path)
        else:
            from sltk.extraction.base import read_video_array

            raw_frames2 = read_video_array(video_path)
            frames = torch.from_numpy(raw_frames2).to(self.config.device)

        results = self._processor.process_frames(frames, base_frame_idx=0)
        # Mirror extract_from_video: process_frames returns None when no person
        # is detected, so guard before indexing into the result dict.
        if results is None:
            return {}

        return results.get("smplx", {})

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
def extract_nlf(
    video_path: str | Path,
    model_path: str,
    output_path: str | Path | None = None,
    smplx_path: str | None = None,
) -> ExtractionResult:
    """
    Quick extraction using NLF.

    Args:
        video_path: Input video path
        model_path: Path to NLF TorchScript model
        output_path: Optional output H5 path
        smplx_path: Optional path to SMPLX neutral model

    Returns:
        ExtractionResult with full-body poses
    """
    config = NLFConfig(
        model_path=model_path,
        smplx_path=smplx_path,
    )
    with NLFExtractor(config) as extractor:
        return extractor.extract_from_video(video_path, output_path)
