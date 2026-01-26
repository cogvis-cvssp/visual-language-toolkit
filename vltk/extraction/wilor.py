"""
WiLoR (Wrist-Led Hand Reconstruction) pose extraction wrapper.

WiLoR provides accurate 3D hand pose estimation with MANO parameters.
This wrapper integrates with the signmunculusisambard pipeline for
GPU-accelerated extraction.

Note: WiLoR requires specific model checkpoints and dependencies.
See: https://github.com/warmshao/WiLoR

Usage:
    from vltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

    config = WiLoRConfig(
        checkpoint_path="path/to/wilor_checkpoint.pth",
        detector_path="path/to/yolo_hand.pt",
    )
    extractor = WiLoRExtractor(config)
    extractor.load_model()
    result = extractor.extract_from_video("video.mp4")
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, Union, List
import numpy as np

from vltk.data.core import PoseSequence
from vltk.extraction.base import (
    PoseExtractor,
    ExtractionConfig,
    ExtractionResult,
    get_video_info,
)


@dataclass
class WiLoRConfig(ExtractionConfig):
    """WiLoR-specific configuration."""
    # Model paths
    checkpoint_path: Optional[str] = None
    config_path: Optional[str] = None
    detector_path: Optional[str] = None

    # Processing parameters
    rescale_factor: float = 2.0
    detection_confidence: float = 0.3
    img_batch_size: int = 128
    det_batch_size: int = 256

    # GPU acceleration
    use_compile: bool = True
    use_amp: bool = True
    use_gpu_decode: bool = True


class WiLoRExtractor(PoseExtractor):
    """
    WiLoR hand pose extractor.

    Extracts 21 3D hand keypoints per hand with MANO parameters.
    Uses YOLO for hand detection and WiLoR for pose estimation.
    """

    def __init__(self, config: Optional[WiLoRConfig] = None):
        super().__init__(config or WiLoRConfig())
        self.config: WiLoRConfig = self.config
        self._processor = None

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
            raise ValueError(
                "WiLoR checkpoint_path required. "
                "Set via WiLoRConfig or load_model(checkpoint_path=...)"
            )

        # Try to import from signmunculusisambard
        try:
            import sys
            wilor_path = Path("/home/ef0036/Projects/signmunculusisambard/Wilor_SIF")
            if wilor_path.exists():
                sys.path.insert(0, str(wilor_path))

            from wilor_processor import WiLORProcessorOptimized, WiLORConfig
        except ImportError:
            raise ImportError(
                "WiLoR processor not found. Ensure signmunculusisambard "
                "is available at /home/ef0036/Projects/signmunculusisambard"
            )

        # Create processor config
        wilor_config = WiLORConfig(
            checkpoint_path=checkpoint,
            cfg_path=config,
            detector_path=detector,
        )

        # Initialize processor
        import torch
        device = torch.device(self.config.device)
        self._processor = WiLORProcessorOptimized(wilor_config, device)
        self._initialized = True

    def extract_from_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> ExtractionResult:
        """Extract hand poses from video using GPU pipeline."""
        if not self._initialized:
            self.load_model()

        video_path = Path(video_path)
        info = get_video_info(video_path)

        try:
            import torch

            # Use GPU video decoding if available
            if self.config.use_gpu_decode:
                frames = self._decode_video_gpu(video_path)
            else:
                from vltk.extraction.base import read_video_frames
                frames = read_video_frames(video_path)
                frames = torch.from_numpy(frames).to(self.config.device)

            # Process frames
            results = self._processor.process_frames(frames, base_frame_idx=0)

            # Convert to PoseSequence
            poses = self._results_to_poses(results, info["fps"], info["num_frames"])

            result = ExtractionResult(
                poses=poses,
                num_frames=info["num_frames"],
                num_detections=results.get("num_detections", 0),
                fps=info["fps"],
                metadata={
                    "source_video": str(video_path),
                    "video_info": info,
                    "extractor": self.name,
                }
            )

            if output_path is not None:
                self._save_wilor_results(results, output_path, info)

            return result

        except Exception as e:
            return ExtractionResult(
                errors=[str(e)],
                fps=info.get("fps", 25.0),
            )

    def _decode_video_gpu(self, video_path: Path) -> "torch.Tensor":
        """Decode video using GPU acceleration."""
        try:
            import decord
            decord.bridge.set_bridge("torch")

            vr = decord.VideoReader(
                str(video_path),
                ctx=decord.gpu(int(self.config.device.split(":")[-1])),
            )
            frames = vr.get_batch(range(len(vr)))
            return frames

        except Exception:
            # Fallback to CPU decoding
            from vltk.extraction.base import read_video_frames
            import torch

            frames = read_video_frames(video_path)
            return torch.from_numpy(frames).to(self.config.device)

    def _results_to_poses(
        self,
        results: Dict[str, Any],
        fps: float,
        num_frames: int,
    ) -> PoseSequence:
        """Convert WiLoR results to PoseSequence."""
        # WiLoR outputs sparse detections with frame_idx
        # Convert to dense (T, N, C) format for PoseSequence

        kpts_3d = results.get("kpts_3d", np.array([]))
        frame_idx = results.get("frame_idx", np.array([]))
        right = results.get("right", np.array([]))

        # Initialize dense arrays (T, 2*21, 3) for left and right hands
        data = np.zeros((num_frames, 42, 3), dtype=np.float32)
        confidence = np.zeros((num_frames, 42), dtype=np.float32)

        # Fill in detected poses
        detection_idx = 0
        for frame in range(num_frames):
            if frame < len(frame_idx):
                start_idx, count = frame_idx[frame]
                for i in range(count):
                    det_idx = start_idx + i
                    if det_idx < len(kpts_3d):
                        is_right = right[det_idx] if det_idx < len(right) else True
                        offset = 21 if is_right else 0
                        data[frame, offset:offset+21] = kpts_3d[det_idx]
                        confidence[frame, offset:offset+21] = 1.0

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
                    "frame_idx": frame_idx,
                }
            }
        )

    def _save_wilor_results(
        self,
        results: Dict[str, Any],
        output_path: Path,
        video_info: Dict[str, Any],
    ) -> None:
        """Save WiLoR results in native H5 format."""
        try:
            import h5py
            import hdf5plugin
        except ImportError:
            raise ImportError("h5py and hdf5plugin required for saving")

        output_path = Path(output_path)
        with h5py.File(output_path, "w") as f:
            # Save detection data
            for key, value in results.items():
                if isinstance(value, np.ndarray):
                    f.create_dataset(
                        key,
                        data=value,
                        **hdf5plugin.LZ4() if self.config.compress else {}
                    )
                elif isinstance(value, dict):
                    grp = f.create_group(key)
                    for k, v in value.items():
                        if isinstance(v, np.ndarray):
                            grp.create_dataset(
                                k, data=v,
                                **hdf5plugin.LZ4() if self.config.compress else {}
                            )

            # Metadata
            f.attrs["fps"] = video_info["fps"]
            f.attrs["num_frames"] = video_info["num_frames"]
            f.attrs["extractor"] = self.name

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract from numpy frames."""
        if not self._initialized:
            self.load_model()

        import torch
        frames_tensor = torch.from_numpy(frames).to(self.config.device)

        results = self._processor.process_frames(frames_tensor, base_frame_idx=0)
        poses = self._results_to_poses(results, fps, len(frames))

        return ExtractionResult(
            poses=poses,
            num_frames=len(frames),
            num_detections=results.get("num_detections", 0),
            fps=fps,
        )


# Convenience function
def extract_wilor(
    video_path: Union[str, Path],
    checkpoint_path: str,
    output_path: Optional[Union[str, Path]] = None,
    detector_path: Optional[str] = None,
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
    extractor = WiLoRExtractor(config)
    return extractor.extract_from_video(video_path, output_path)
