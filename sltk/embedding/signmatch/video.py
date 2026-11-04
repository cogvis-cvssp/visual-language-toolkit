"""Video decoding and windowing for SignMatch's two branches.

Ported from the SignMatch repository so embeddings match the paper's: the same
frame sampling, edge padding and window grid. Frames go through SignRep's
:class:`~sltk.embedding.pipeline.FrameTransform` (resize to 224, ImageNet
normalisation), which is the transform SignMatch uses.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from sltk.embedding.signmatch.config import FPS, MAX_DICTIONARY_FRAMES, STRIDE, WINDOW

logger = logging.getLogger(__name__)

_transform = None


def to_model_input(frames) -> torch.Tensor:
    """RGB uint8 frames -> ``(T, 3, 224, 224)`` float32, ImageNet-normalised."""
    global _transform
    if _transform is None:
        from sltk.embedding.pipeline import FrameTransform

        _transform = FrameTransform()
    return torch.stack([_transform(frame) for frame in frames])


def iter_frames(path: str | Path) -> Iterator[np.ndarray]:
    """Decode a video one RGB frame at a time."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def video_info(path: str | Path) -> tuple[float, int]:
    """``(fps, frame count)`` from the container, warning when it is not 25 fps."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or FPS
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if abs(fps - FPS) > 1.0:
        logger.warning(
            "%s is %.2f fps; SignMatch was trained on %g fps video, so matches may degrade.",
            Path(path).name,
            fps,
            FPS,
        )
    return fps, total_frames


def read_frames(path: str | Path) -> list[np.ndarray]:
    """Every RGB frame of a (short) video."""
    frames = list(iter_frames(path))
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return frames


def dictionary_frame_indices(first: int, last: int) -> np.ndarray:
    """Every second frame of the inclusive span ``[first, last]``, at most 80."""
    indices = np.arange(first, last + 1, 2)
    if len(indices) > MAX_DICTIONARY_FRAMES:
        keep = np.round(np.linspace(0, len(indices) - 1, MAX_DICTIONARY_FRAMES)).astype(int)
        indices = indices[keep]
    return indices


def to_windows(frames: torch.Tensor) -> torch.Tensor:
    """``(T, C, H, W)`` -> ``(N, C, 32, H, W)``, edge frames padding ``T`` to the grid."""
    n = len(frames)
    target = WINDOW if n <= WINDOW else WINDOW + math.ceil((n - WINDOW) / STRIDE) * STRIDE
    pad = target - n
    left = pad // 2
    padded = torch.cat(
        [frames[:1].repeat(left, 1, 1, 1), frames, frames[-1:].repeat(pad - left, 1, 1, 1)]
    )
    return padded.unfold(0, WINDOW, STRIDE).permute(0, 1, 4, 2, 3)


def iter_continuous_windows(
    path: str | Path, frame_stride: int = 1, stride: int = STRIDE, block_frames: int = 1024
) -> Iterator[tuple[torch.Tensor, list[tuple[int, int]]]]:
    """Stream a continuous video as ``(windows, spans)`` blocks.

    A span is the window's source frames, ``(start, end)`` with ``end``
    exclusive. A video shorter than one window yields a single edge-padded window.
    """
    buffer: list[np.ndarray] = []
    first = 0
    # Kept frames still to drop before the next window starts, when `stride`
    # reaches past the block.
    skip = 0
    for i, frame in enumerate(iter_frames(path)):
        if i % frame_stride:
            continue
        if skip:
            skip -= 1
            continue
        buffer.append(frame)
        if len(buffer) >= max(block_frames, WINDOW):
            count = (len(buffer) - WINDOW) // stride + 1
            yield _windows(buffer, first, count, stride, frame_stride)
            first += count * stride
            skip = max(count * stride - len(buffer), 0)
            buffer = buffer[count * stride :]
    if len(buffer) >= WINDOW:
        count = (len(buffer) - WINDOW) // stride + 1
        yield _windows(buffer, first, count, stride, frame_stride)
    elif buffer and first == 0:
        yield to_windows(to_model_input(buffer)), [(0, (len(buffer) - 1) * frame_stride + 1)]


def _windows(frames, first, count, stride, frame_stride):
    windows = to_model_input(frames).unfold(0, WINDOW, stride)[:count].permute(0, 1, 4, 2, 3)
    starts = [first + k * stride for k in range(count)]
    spans = [(start * frame_stride, (start + WINDOW - 1) * frame_stride + 1) for start in starts]
    return windows.contiguous(), spans


def read_window(path: str | Path, start: int, length: int = WINDOW) -> list[np.ndarray]:
    """``length`` RGB frames from ``start``, the last repeated past the video's end."""
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(length):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames read from {path} at frame {start}")
    return frames + [frames[-1]] * (length - len(frames))
