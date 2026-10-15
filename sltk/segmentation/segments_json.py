"""Read the sign segments that ``sltk segment -f json`` writes (torch-free).

The JSON is ``{video_name: {"fps": ..., "num_frames": ..., "segments": [...]}}``,
or with ``"persons": {"<id>": {"segments": [...]}}`` instead of ``"segments"`` for
a multi-person video; a bare ``[{"start_frame": ..., "end_frame": ...}, ...]``
list is accepted too. Frames are inclusive and count from the first frame that
was segmented: when ``sltk segment`` ran on part of a video (``--start``),
``start_frame_offset`` (or, in older files, ``start_sec``) places them in the
whole video.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class VideoSegments:
    """One video's (and one person's) segments, as read by :func:`read_segments_json`.

    Attributes:
        spans: Inclusive ``(start_frame, end_frame)`` pairs, in file order.
        video_key: The video's key in the JSON (``None`` for a bare list).
        person_id: The person the segments belong to, for a multi-person video.
        fps: Frame rate recorded with the segments, if any.
        num_frames: Frames that were segmented, if recorded.
        frame_offset: Add to a span's frames to get frames of the whole video.
    """

    spans: list[tuple[int, int]] = field(default_factory=list)
    video_key: str | None = None
    person_id: int | None = None
    fps: float | None = None
    num_frames: int | None = None
    frame_offset: int = 0


def read_segments_json(
    path: str | Path,
    video_key: str | None = None,
    person_id: int | None = None,
    default_person_id: int | None = None,
) -> VideoSegments:
    """Read one video's segments from a ``sltk segment`` JSON file.

    In a multi-person document the ``persons`` keys are person ids. The person
    is ``person_id`` if given, else ``default_person_id`` when the file has
    segments for it, else the only person.

    Args:
        path: The JSON file.
        video_key: Which video, when the file holds several.
        person_id: Which person, when the video has several.
        default_person_id: Person to fall back on (e.g. a pose file's primary signer).

    Raises:
        ValueError: If the video or person is ambiguous or not in the file, or
            the file is not a segments document.
    """
    path = Path(path)
    data = json.loads(path.read_text())

    if isinstance(data, list):
        return VideoSegments(spans=_spans(data, path))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: not a segments JSON (expected an object or a list)")

    if video_key is None:
        if len(data) != 1:
            raise ValueError(
                f"{path} has segments for several videos ({', '.join(data)}); pick one"
            )
        video_key = next(iter(data))
    elif video_key not in data:
        raise ValueError(f"Video {video_key!r} not found in {path}; available: {', '.join(data)}")
    entry = data[video_key]
    if isinstance(entry, list):  # {video: [segments]}
        entry = {"segments": entry}

    chosen: int | None = None
    if "persons" in entry:
        persons = entry["persons"]
        if person_id is not None:
            key = str(person_id)
        elif default_person_id is not None and str(default_person_id) in persons:
            key = str(default_person_id)
        elif len(persons) == 1:
            key = next(iter(persons))
        else:
            raise ValueError(
                f"{path} has segments for several people ({', '.join(persons)}); "
                "pick one by person id"
            )
        if key not in persons:
            raise ValueError(
                f"Person id {key} not found in {path}; available: {', '.join(persons)}"
            )
        entries = persons[key]["segments"]
        chosen = int(key)
    elif "segments" in entry:
        entries = entry["segments"]
    else:
        raise ValueError(f"{path}: video {video_key!r} has neither 'segments' nor 'persons'")

    fps = float(entry["fps"]) if entry.get("fps") else None
    return VideoSegments(
        spans=_spans(entries, path),
        video_key=video_key,
        person_id=chosen,
        fps=fps,
        num_frames=int(entry["num_frames"]) if "num_frames" in entry else None,
        frame_offset=_frame_offset(entry, entries, fps),
    )


def _spans(entries: list[dict[str, Any]], path: Path) -> list[tuple[int, int]]:
    try:
        return [(int(e["start_frame"]), int(e["end_frame"])) for e in entries]
    except (KeyError, TypeError) as err:
        raise ValueError(f"{path}: every segment needs start_frame and end_frame") from err


def _frame_offset(entry: dict[str, Any], entries: list[dict[str, Any]], fps: float | None) -> int:
    """``start_frame_offset`` if recorded, else recovered from the first segment's
    ``start_sec`` (written as ``(start_frame + offset) / fps``), else 0."""
    if "start_frame_offset" in entry:
        return int(entry["start_frame_offset"])
    if fps and entries and "start_sec" in entries[0]:
        first = entries[0]
        return round(float(first["start_sec"]) * fps) - int(first["start_frame"])
    return 0
