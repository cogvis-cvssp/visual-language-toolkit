"""Utilities for parsing video time/frame specifications.

Accepted formats for ``--start``/``--end`` CLI options:

* Plain integer → frame number (e.g. ``"450"``)
* Bare decimal → seconds (e.g. ``"30.5"``)
* ``MM:SS`` or ``MM:SS.ff`` → time code
* ``HH:MM:SS`` or ``HH:MM:SS.ff`` → time code
"""

from __future__ import annotations


def _parse_timecode(spec: str) -> float:
    """Parse a colon-separated time code to seconds."""
    parts = spec.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Invalid time code {spec!r}: expected MM:SS or HH:MM:SS")


def resolve_frame_spec(spec: str, fps: float) -> int:
    """Resolve a frame-number or time-code string to an integer frame index.

    Args:
        spec: An integer frame number (``"450"``) or time code (``"0:00:30.5"``).
        fps: Frames per second used for time → frame conversion.

    Returns:
        Zero-based frame index.
    """
    spec = spec.strip()
    try:
        return int(spec)
    except ValueError:
        pass
    seconds = _parse_timecode(spec) if ":" in spec else float(spec)
    return int(round(seconds * fps))


def resolve_frame_range(
    start_spec: str | None,
    end_spec: str | None,
    fps: float,
    num_frames: int,
) -> tuple[int, int]:
    """Resolve ``--start``/``--end`` CLI specs to a ``(start, end)`` frame pair.

    ``end`` is exclusive (Python slice semantics).  Both values are clamped to
    ``[0, num_frames]``.

    Args:
        start_spec: Start spec or ``None`` (defaults to 0).
        end_spec: End spec or ``None`` (defaults to ``num_frames``).
        fps: Video frame rate used for time → frame conversion.
        num_frames: Total frames in the video (upper bound for clamping).

    Returns:
        ``(start_frame, end_frame)`` with ``end_frame`` exclusive.

    Raises:
        ValueError: If the resolved range is empty or inverted.
    """
    start = 0 if start_spec is None else resolve_frame_spec(start_spec, fps)
    end = num_frames if end_spec is None else resolve_frame_spec(end_spec, fps)

    start = max(0, min(start, num_frames))
    end = max(0, min(end, num_frames))

    if end <= start:
        raise ValueError(
            f"Empty range: --start resolves to frame {start}, --end resolves to frame {end}"
            f" (video has {num_frames} frames)"
        )
    return start, end
