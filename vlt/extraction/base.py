"""
Base classes for pose extraction.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vlt.data.core import PoseSequence
from vlt.exceptions import ValidationError

logger = logging.getLogger(__name__)


@dataclass
class ExtractionConfig:
    """Base configuration for all pose extractors.

    Attributes:
        device: Torch device string (e.g., ``"cuda:0"``, ``"cpu"``).
        batch_size: Number of frames processed per GPU forward pass.  Higher
            values use more VRAM but improve throughput.
        confidence_threshold: Minimum detection confidence in ``[0, 1]``.
            Detections below this score are discarded.
        output_format: File format for saved results (currently ``"h5"`` only).
        compress: Apply compression (LZ4 or gzip fallback) when writing H5.
        verbose: Print progress messages to stdout.
        extra: Arbitrary key-value metadata passed through to processors.
    """

    device: str = "auto"
    batch_size: int = 32
    confidence_threshold: float = 0.5
    output_format: str = "h5"
    compress: bool = True
    verbose: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        from vlt.utils.device import resolve_device

        self.device = resolve_device(self.device)


@dataclass
class ExtractionResult:
    """Result from pose extraction.

    Attributes:
        poses: Extracted keypoints / parameters as a :class:`PoseSequence`,
            or ``None`` if extraction failed completely.
        metadata: Dict with ``"source_video"``, ``"video_info"``, and
            ``"extractor"`` keys (populated by each extractor).
        num_frames: Total frames in the source video.
        num_detections: Number of frames where at least one detection was found.
        fps: Video frame rate.
        errors: List of error strings.  Non-empty means extraction partially
            or fully failed.  Check :attr:`success` as a shortcut.
    """

    poses: PoseSequence | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    num_frames: int = 0
    num_detections: int = 0
    fps: float = 25.0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        """``True`` when ``poses`` is not None and ``errors`` is empty."""
        return self.poses is not None and len(self.errors) == 0


class PoseExtractor(ABC):
    """Abstract base class for pose extraction.

    All extractors inherit from this class and share a common API:

    Subclass contract:
        * Implement :meth:`name`, :meth:`output_format`, :meth:`load_model`,
          :meth:`extract_from_video`, and :meth:`extract_from_frames`.
        * ``extract_from_video`` must auto-call ``load_model()`` if the model
          has not been loaded yet.
        * When ``output_path`` is not ``None``, ``extract_from_video`` saves
          results to an H5 file at that path.  When ``None``, no file is
          written — results are only returned in memory.
        * Extraction failures are captured in
          :attr:`ExtractionResult.errors`, not raised as exceptions.
        * All extractors support the context-manager protocol
          (``with Extractor() as ext: ...``) for automatic resource cleanup.
    """

    def __init__(self, config: ExtractionConfig | None = None):
        """
        Initialize the extractor.

        Args:
            config: Extraction configuration
        """
        self.config = config or ExtractionConfig()
        self._model = None
        self._initialized = False

    def __del__(self):
        """Destructor to ensure resources are released."""
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        """Release resources. Override in subclasses for specific cleanup."""
        self._model = None
        self._initialized = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Extractor name."""
        pass

    @property
    @abstractmethod
    def output_format(self) -> str:
        """Output pose format (e.g., 'mediapipe', 'wilor', 'smplx')."""
        pass

    @property
    def is_initialized(self) -> bool:
        """Check if model is loaded."""
        return self._initialized

    @abstractmethod
    def load_model(self, **kwargs) -> None:
        """Load the extraction model."""
        pass

    @abstractmethod
    def extract_from_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> ExtractionResult:
        """Extract poses from a video file.

        Args:
            video_path: Path to input video file.  Supported codecs depend on
                the backend (typically MP4, AVI, MOV).
            output_path: If provided, saves extraction results to this H5 file
                path.  Parent directories are created automatically.  If
                ``None`` (the default), no file is written.
            start_frame: First frame to process (inclusive, 0-based).
            end_frame: Last frame to process (exclusive).  ``None`` means the
                end of the video.

        Returns:
            :class:`ExtractionResult` with ``poses``, ``num_frames``,
            ``num_detections``, ``fps``, ``metadata``, and ``errors``.
            ``num_frames`` reflects the size of the extracted subset, not the
            full video.

        Note:
            Extraction failures are *not* raised — they are captured in
            ``result.errors``.  Check ``result.success`` to determine
            whether extraction succeeded.  If the model has not been loaded,
            ``load_model()`` is called automatically.
        """
        pass

    @abstractmethod
    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract poses from numpy frames.

        Args:
            frames: ``(T, H, W, 3)`` uint8 RGB array of video frames.
            fps: Frame rate used to construct the output
                :class:`~vlt.data.core.PoseSequence`.

        Returns:
            :class:`ExtractionResult` with ``poses`` and ``metadata``.
        """
        pass

    def save_results(
        self,
        result: ExtractionResult,
        output_path: str | Path,
    ) -> Path:
        """
        Save extraction results to file.

        Args:
            result: ExtractionResult to save
            output_path: Output file path

        Returns:
            Path to saved file
        """
        from vlt.io.h5 import save_poses_h5

        output_path = Path(output_path)

        if result.poses is not None:
            save_poses_h5(
                result.poses,
                output_path,
                metadata=result.metadata,
                compress=self.config.compress,
            )

        return output_path

    def process_batch(
        self,
        video_paths: list[str | Path],
        output_dir: str | Path,
        skip_existing: bool = True,
    ) -> dict[str, ExtractionResult]:
        """
        Process multiple videos.

        Args:
            video_paths: List of video paths
            output_dir: Output directory
            skip_existing: Skip if output exists

        Returns:
            Dictionary mapping video path to result
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {}
        for video_path in video_paths:
            video_path = Path(video_path)
            output_path = output_dir / f"{video_path.stem}.h5"

            if skip_existing and output_path.exists():
                if self.config.verbose:
                    print(f"Skipping {video_path.name} (exists)")
                continue

            if self.config.verbose:
                print(f"Processing {video_path.name}...")

            try:
                result = self.extract_from_video(video_path, output_path)
                results[str(video_path)] = result
            except FileNotFoundError as e:
                error_msg = f"Video file not found: {e}"
                logger.error(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")
            except PermissionError as e:
                error_msg = f"Permission denied accessing video: {e}"
                logger.error(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")
            except OSError as e:
                error_msg = f"IO error processing video: {e}"
                logger.error(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")
            except ValueError as e:
                error_msg = f"Invalid video data: {e}"
                logger.error(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")
            except RuntimeError as e:
                error_msg = f"Runtime error during extraction: {e}"
                logger.error(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")
            except Exception as e:
                # Catch any other unexpected errors, log with full traceback
                error_msg = f"Unexpected error processing {video_path.name}: {e}"
                logger.exception(error_msg)
                results[str(video_path)] = ExtractionResult(errors=[error_msg])
                if self.config.verbose:
                    print(f"  Error: {error_msg}")

        return results


def get_video_info(video_path: str | Path) -> dict[str, Any]:
    """
    Get video metadata.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with fps, num_frames, width, height
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python required: pip install opencv-python")

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValidationError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            logger.warning(
                "Could not read FPS from %s (got %s), defaulting to 25.0",
                video_path.name,
                fps,
            )
            fps = 25.0

        info = {
            "fps": fps,
            "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        return info
    finally:
        cap.release()


def get_frame_count(video_path: str | Path) -> int:
    """Return the number of decodable frames in a video.

    Uses decord (the same backend as :func:`decode_video_frames`) so the count
    matches the frames the extractors actually iterate over, falling back to
    OpenCV's ``CAP_PROP_FRAME_COUNT`` when decord is unavailable.  Used to bound
    the chunked-decode loop without reading every frame into memory first.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    try:
        import decord

        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        return len(vr)
    except Exception:  # pragma: no cover - decord backend specific
        return int(get_video_info(video_path)["num_frames"])


def merge_detection_results(batch_results: list[dict]) -> dict:
    """Concatenate per-detection extractor results across decoded chunks.

    Each chunk result is a dict of flat per-detection arrays (concatenated along
    axis 0), scalar counters (summed), and nested model-parameter groups such as
    ``"mano"`` / ``"smplx"`` (recursed one level).  Callers are responsible for
    handling the empty case (``batch_results == []``) before calling this.
    """
    merged: dict = {}
    for key in batch_results[0]:
        vals = [r[key] for r in batch_results if key in r]
        if isinstance(vals[0], np.ndarray):
            merged[key] = np.concatenate(vals, axis=0)
        elif isinstance(vals[0], (int, float)):
            merged[key] = sum(vals)
        elif isinstance(vals[0], dict):
            sub_merged: dict = {}
            for sub_key in vals[0]:
                sub_vals = [v[sub_key] for v in vals if sub_key in v]
                if isinstance(sub_vals[0], np.ndarray):
                    sub_merged[sub_key] = np.concatenate(sub_vals, axis=0)
                else:
                    sub_merged[sub_key] = sub_vals[-1]
            merged[key] = sub_merged
        else:
            merged[key] = vals[-1]
    return merged


def read_video_frames(
    video_path: str | Path,
    start_frame: int = 0,
    end_frame: int | None = None,
    step: int = 1,
    batch_size: int = 256,
    show_progress: bool = True,
):
    """Stream video frames as ``(T, H, W, 3)`` uint8 RGB batches.

    This is a generator so the whole clip is never held in memory at once: it
    reads sequentially from the OpenCV capture and yields at most ``batch_size``
    frames per batch, keeping peak host memory bounded regardless of clip
    length.  Use :func:`read_video_array` when a caller genuinely needs the
    full requested range as a single array.

    Args:
        video_path: Path to video file.
        start_frame: Starting frame index (inclusive, 0-based).
        end_frame: Ending frame index (exclusive).  ``None`` = end of video.
        step: Frame step.
        batch_size: Maximum frames per yielded batch.
        show_progress: Display a "Reading video" tqdm bar.  Disable when the
            caller drives its own progress bar (e.g. a chunked extract loop)
            so the decode bar does not spam the terminal once per chunk.

    Yields:
        ``(T, H, W, 3)`` uint8 RGB arrays with ``1 <= T <= batch_size``.
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python required: pip install opencv-python")

    cap = cv2.VideoCapture(str(video_path))
    # Wrap the decode path in try/finally so the capture handle is always
    # released even if cap.set/cap.read/cvtColor/np.array raises (corrupt
    # frame, MemoryError), matching get_video_info() above.
    truncated_at = None
    decoded = 0
    try:
        if end_frame is None:
            end_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        from tqdm import tqdm

        batch: list[np.ndarray] = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        total = (end_frame - start_frame + step - 1) // step

        for i in tqdm(
            range(start_frame, end_frame, step),
            total=total,
            desc="Reading video",
            disable=not show_progress,
        ):
            ret, frame = cap.read()
            if not ret:
                truncated_at = i
                break
            # Convert BGR to RGB
            batch.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            decoded += 1
            # Flush a full batch so no more than ``batch_size`` frames are held.
            if len(batch) >= batch_size:
                yield np.array(batch)
                batch = []
        if batch:
            yield np.array(batch)
    finally:
        cap.release()

    # CAP_PROP_FRAME_COUNT is an estimate for many codecs; a failed read mid-
    # stream silently truncates the clip and desyncs frame indices from other
    # extractors.  Surface it instead of dropping frames quietly.
    if truncated_at is not None and truncated_at < end_frame - step:
        logger.warning(
            "OpenCV stopped decoding %s at frame %d (reported count %d); "
            "decoded %d frames. Downstream frame indices may be affected.",
            Path(video_path).name,
            truncated_at,
            end_frame,
            decoded,
        )


def read_video_array(
    video_path: str | Path,
    start_frame: int = 0,
    end_frame: int | None = None,
    step: int = 1,
    show_progress: bool = True,
) -> np.ndarray:
    """Collect :func:`read_video_frames` into a single ``(T, H, W, 3)`` array.

    Convenience for callers (e.g. a bounded per-chunk decode) that need the full
    requested range materialized.  Prefer iterating :func:`read_video_frames`
    directly when the range spans a whole clip and can be processed in batches.

    ``show_progress`` is forwarded to :func:`read_video_frames`; disable it when
    the caller drives its own progress bar.
    """
    batches = [
        b
        for b in read_video_frames(
            video_path, start_frame, end_frame, step, show_progress=show_progress
        )
    ]
    if not batches:
        return np.empty((0,), dtype=np.uint8)
    return np.concatenate(batches, axis=0)


def decode_video_frames(
    video_path: str | Path,
    start_frame: int = 0,
    end_frame: int | None = None,
    show_progress: bool = True,
) -> np.ndarray:
    """Decode video frames as ``(T, H, W, 3)`` uint8 RGB.

    Prefers decord (CPU) so the frame count and ordering match the rest of the
    extraction pipeline — RTMPose and NLF also decode with decord, whereas a
    raw OpenCV ``CAP_PROP_FRAME_COUNT`` can disagree for re-encoded clips (e.g.
    Phoenix) and desync the per-frame fusion in SMPLFX fitting.  Falls back to
    OpenCV (:func:`read_video_frames`) when decord is unavailable or errors.

    Args:
        video_path: Path to the input video file.
        start_frame: First frame to decode (inclusive, 0-based).
        end_frame: Last frame to decode (exclusive).  ``None`` decodes to end.
        show_progress: Print a decode notice (or show the OpenCV fallback's tqdm bar).
            Disable when the caller drives its own progress bar (e.g. a chunked
            extract loop) so the decode bar does not spam the terminal per chunk.

    Returns:
        ``(T, H, W, 3)`` uint8 RGB array where ``T`` is the number of decoded
        frames in the requested range.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    try:
        import decord
    except ImportError:
        logger.info("decord not installed; decoding %s with OpenCV.", video_path.name)
        return read_video_array(
            video_path, start_frame=start_frame, end_frame=end_frame, show_progress=show_progress
        )

    try:
        vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
        total = len(vr)
        frame_end = total if end_frame is None else min(end_frame, total)
        frame_indices = list(range(start_frame, frame_end))
        if show_progress:
            print(f"Decoding {len(frame_indices)} frames with decord...")
        batch = vr.get_batch(frame_indices)
        # Robust to whichever global decord bridge is active (native vs torch).
        if hasattr(batch, "asnumpy"):
            frames = batch.asnumpy()
        else:  # torch bridge set elsewhere in the process
            frames = batch.detach().cpu().numpy()
        return np.ascontiguousarray(frames).astype(np.uint8, copy=False)
    except Exception as e:  # pragma: no cover - decord backend specific
        logger.warning(
            "decord decode failed for %s (%s); falling back to OpenCV.",
            video_path.name,
            e,
        )
        return read_video_array(
            video_path, start_frame=start_frame, end_frame=end_frame, show_progress=show_progress
        )
