"""Output format handlers for segmentation predictions.

Supports saving predictions as:
- PT: PyTorch dict {video_name: tensor}
- JSON: Structured segments with timestamps
- ELAN: EAF XML file compatible with ELAN annotation software

Multi-person predictions use keys of the form ``{stem}__person_{N}`` (produced
by :func:`~sltk.segmentation.base.BaseSegmenter.run_h5` when an NLF companion
file is provided).  The formatters detect this pattern and produce grouped
output: JSON nests persons under a ``persons`` key; ELAN creates one tier per
person named ``{stem}_person_{N}_segmentation``.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent

import torch

from sltk.exceptions import FormatError
from sltk.segmentation.postprocess import extract_segments

# Separator written by h5_to_features_multi_person for multi-person keys
_PERSON_SEP = "__person_"


class OutputFormat(Enum):
    PT = "pt"
    JSON = "json"
    ELAN = "elan"


# ---------------------------------------------------------------------------
# Key parsing helpers
# ---------------------------------------------------------------------------


def _parse_key(key: str) -> tuple[str, int | None]:
    """Split a prediction key into ``(stem, person_idx)``.

    Returns ``(key, None)`` for single-person keys.
    """
    if _PERSON_SEP in key:
        stem, idx_str = key.rsplit(_PERSON_SEP, 1)
        try:
            return stem, int(idx_str)
        except ValueError:
            pass
    return key, None


def _group_predictions(
    predictions: dict[str, torch.Tensor],
) -> dict[str, dict[int | None, torch.Tensor]]:
    """Group a flat predictions dict by video stem.

    Single-person entry ``"video_foo"`` becomes ``{"video_foo": {None: tensor}}``.
    Multi-person entries ``"video_foo__person_0"`` / ``"video_foo__person_1"``
    become ``{"video_foo": {0: tensor, 1: tensor}}``.
    """
    grouped: dict[str, dict[int | None, torch.Tensor]] = {}
    for key, labels in predictions.items():
        stem, person = _parse_key(key)
        grouped.setdefault(stem, {})[person] = labels
    return grouped


# ---------------------------------------------------------------------------
# ELAN / media helpers
# ---------------------------------------------------------------------------


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".mpg": "video/mpeg",
        ".mpeg": "video/mpeg",
        ".wav": "audio/x-wav",
    }.get(ext, "video/mp4")


def _relative_media_path(media: Path, eaf: Path) -> str | None:
    try:
        return str(media.resolve().relative_to(eaf.resolve().parent))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save_predictions(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fmt: OutputFormat,
    fps: float = 25.0,
    media_path: Path | str | None = None,
    min_frames: int = 1,
    start_frame_offset: int = 0,
) -> Path:
    """Save predictions in the specified format.

    Args:
        predictions: Dict mapping video name to label tensor (0=OUT, 1=IN, 2=BEGIN).
            Multi-person keys use the form ``{stem}__person_{N}``.
        output_path: Path to save the output file.
        fmt: Output format (PT, JSON, or ELAN).
        fps: Frames per second for time conversion.
        media_path: Optional media file path (used for ELAN format).
        min_frames: Discard segments shorter than this many frames.
        start_frame_offset: Frame index of the first extracted frame in the
            original video.  Added to all segment frame indices before
            converting to timestamps, so output times reference the full video
            rather than the extracted subset.

    Returns:
        Path to the saved file.
    """
    output_path = Path(output_path)
    if fmt == OutputFormat.PT:
        return save_as_pt(predictions, output_path)
    elif fmt == OutputFormat.JSON:
        return save_as_json(
            predictions,
            output_path,
            fps,
            min_frames=min_frames,
            start_frame_offset=start_frame_offset,
        )
    elif fmt == OutputFormat.ELAN:
        return save_as_elan(
            predictions,
            output_path,
            fps,
            media_path=media_path,
            min_frames=min_frames,
            start_frame_offset=start_frame_offset,
        )
    else:
        raise FormatError(f"Unknown output format: {fmt}")


def save_as_pt(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    torch.save(predictions, output_path)
    return output_path


# ---------------------------------------------------------------------------
# Internal segment extraction
# ---------------------------------------------------------------------------


def _extract_segments_from_labels(labels: torch.Tensor, min_frames: int = 1) -> list[dict]:
    return [
        {"start_frame": int(start), "end_frame": int(end)}
        for start, end in extract_segments(labels, min_frames=min_frames)
    ]


def _add_timestamps(segments: list[dict], fps: float, start_frame_offset: int = 0) -> None:
    for seg in segments:
        seg["start_sec"] = round((seg["start_frame"] + start_frame_offset) / fps, 4)
        seg["end_sec"] = round((seg["end_frame"] + 1 + start_frame_offset) / fps, 4)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def save_as_json(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fps: float = 25.0,
    min_frames: int = 1,
    start_frame_offset: int = 0,
) -> Path:
    """Save as structured JSON with segments and timestamps.

    Single-person videos:
        ``{"video_foo": {"fps": …, "num_frames": …, "start_frame_offset": …, "segments": […]}}``

    Multi-person videos:
        ``{"video_foo": {"fps": …, "num_frames": …, "start_frame_offset": …,
        "persons": {"0": {"segments": […]}, …}}}``

    Segment frames count from the first segmented frame; ``start_frame_offset``
    is that frame's index in the whole video (read back by
    :func:`~sltk.segmentation.segments_json.read_segments_json`).
    """
    output_path = Path(output_path)
    result: dict = {}

    for stem, person_map in _group_predictions(predictions).items():
        is_multi = not (len(person_map) == 1 and None in person_map)
        any_labels = next(iter(person_map.values()))

        if is_multi:
            persons_out: dict[str, dict] = {}
            for person_idx, labels in sorted(person_map.items(), key=lambda x: x[0] or 0):
                segs = _extract_segments_from_labels(labels, min_frames=min_frames)
                _add_timestamps(segs, fps, start_frame_offset=start_frame_offset)
                persons_out[str(person_idx)] = {"segments": segs}
            result[stem] = {
                "fps": fps,
                "num_frames": len(any_labels),
                "start_frame_offset": start_frame_offset,
                "persons": persons_out,
            }
        else:
            labels = any_labels
            segs = _extract_segments_from_labels(labels, min_frames=min_frames)
            _add_timestamps(segs, fps, start_frame_offset=start_frame_offset)
            result[stem] = {
                "fps": fps,
                "num_frames": len(labels),
                "start_frame_offset": start_frame_offset,
                "segments": segs,
            }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    return output_path


# ---------------------------------------------------------------------------
# ELAN
# ---------------------------------------------------------------------------


def save_as_elan(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fps: float = 25.0,
    media_path: Path | str | None = None,
    min_frames: int = 1,
    start_frame_offset: int = 0,
) -> Path:
    """Save as ELAN EAF XML file.

    Single-person videos produce one tier named ``{stem}_segmentation``.
    Multi-person videos produce one tier per person named
    ``{stem}_person_{N}_segmentation``.

    Args:
        predictions: Dict mapping video name (or ``{stem}__person_{N}``) to label tensor.
        output_path: Path to save the EAF file.
        fps: Frames per second for time conversion.
        media_path: Optional path to the media file.
        min_frames: Discard segments shorter than this many frames.
        start_frame_offset: Frame index of the first extracted frame in the
            original video, added to all timestamps so they reference the full
            video when a subset was extracted with ``--start``/``--end``.
    """
    output_path = Path(output_path)

    root = Element("ANNOTATION_DOCUMENT")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:noNamespaceSchemaLocation", "http://www.mpi.nl/tools/elan/EAFv3.0.xsd")
    root.set("AUTHOR", "sltk-segmentation")
    root.set("FORMAT", "3.0")

    header = SubElement(root, "HEADER")
    header.set("MEDIA_FILE", "")
    header.set("TIME_UNITS", "milliseconds")

    if media_path is not None:
        media_path = Path(media_path).resolve()
        md = SubElement(header, "MEDIA_DESCRIPTOR")
        md.set("MEDIA_URL", media_path.as_uri())
        md.set("MIME_TYPE", _guess_mime(media_path))
        relative = _relative_media_path(media_path, output_path)
        if relative:
            md.set("RELATIVE_MEDIA_URL", f"./{relative}")

    time_order = SubElement(root, "TIME_ORDER")
    ts_id = 1

    for stem, person_map in _group_predictions(predictions).items():
        is_multi = not (len(person_map) == 1 and None in person_map)

        for person_idx, labels in sorted(
            person_map.items(), key=lambda x: (x[0] is not None, x[0] or 0)
        ):
            segments = _extract_segments_from_labels(labels, min_frames=min_frames)

            tier_id = (
                f"{stem}_person_{person_idx}_segmentation" if is_multi else f"{stem}_segmentation"
            )

            tier = SubElement(root, "TIER")
            tier.set("LINGUISTIC_TYPE_REF", "default-lt")
            tier.set("TIER_ID", tier_id)

            for seg_idx, seg in enumerate(segments):
                start_ms = int((seg["start_frame"] + start_frame_offset) / fps * 1000)
                end_ms = int((seg["end_frame"] + 1 + start_frame_offset) / fps * 1000)

                ts_start = SubElement(time_order, "TIME_SLOT")
                ts_start.set("TIME_SLOT_ID", f"ts{ts_id}")
                ts_start.set("TIME_VALUE", str(start_ms))
                ts_start_id = f"ts{ts_id}"
                ts_id += 1

                ts_end = SubElement(time_order, "TIME_SLOT")
                ts_end.set("TIME_SLOT_ID", f"ts{ts_id}")
                ts_end.set("TIME_VALUE", str(end_ms))
                ts_end_id = f"ts{ts_id}"
                ts_id += 1

                annotation = SubElement(tier, "ANNOTATION")
                alignable = SubElement(annotation, "ALIGNABLE_ANNOTATION")
                alignable.set(
                    "ANNOTATION_ID",
                    f"a{stem}_{seg_idx}" if not is_multi else f"a{stem}_p{person_idx}_{seg_idx}",
                )
                alignable.set("TIME_SLOT_REF1", ts_start_id)
                alignable.set("TIME_SLOT_REF2", ts_end_id)
                value = SubElement(alignable, "ANNOTATION_VALUE")
                value.text = "SIGN"

    lt = SubElement(root, "LINGUISTIC_TYPE")
    lt.set("LINGUISTIC_TYPE_ID", "default-lt")
    lt.set("TIME_ALIGNABLE", "true")
    lt.set("GRAPHIC_REFERENCES", "false")

    indent(root)
    tree = ElementTree(root)
    tree.write(output_path, encoding="unicode", xml_declaration=True)
    return output_path
