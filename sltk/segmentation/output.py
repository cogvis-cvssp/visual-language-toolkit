"""Output format handlers for segmentation predictions.

Supports saving predictions as:
- PT: PyTorch dict {video_name: tensor}
- JSON: Structured segments with timestamps
- ELAN: EAF XML file compatible with ELAN annotation software
- Spotted ELAN: EAF with per-dictionary gloss rank/score tiers

Adapted from segmenterv2/segmenter/inference/output.py.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent

import torch

from sltk.exceptions import FormatError
from sltk.segmentation.postprocess import extract_segments


class OutputFormat(Enum):
    PT = "pt"
    JSON = "json"
    ELAN = "elan"


def _guess_mime(path: Path) -> str:
    """Return MIME type for common video formats."""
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
    """Try to compute a relative path from the EAF to the media file."""
    try:
        return str(media.resolve().relative_to(eaf.resolve().parent))
    except ValueError:
        return None


def save_predictions(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fmt: OutputFormat,
    fps: float = 25.0,
    media_path: Path | str | None = None,
    min_frames: int = 1,
) -> Path:
    """Save predictions in the specified format.

    Args:
        predictions: Dict mapping video name to label tensor (0=OUT, 1=IN, 2=BEGIN).
        output_path: Path to save the output file.
        fmt: Output format (PT, JSON, or ELAN).
        fps: Frames per second for time conversion.
        media_path: Optional media file path (used for ELAN format).
        min_frames: Discard segments shorter than this many frames. Default 1
            keeps everything; use 2+ to suppress single-frame noise.

    Returns:
        Path to the saved file.
    """
    output_path = Path(output_path)
    if fmt == OutputFormat.PT:
        return save_as_pt(predictions, output_path)
    elif fmt == OutputFormat.JSON:
        return save_as_json(predictions, output_path, fps, min_frames=min_frames)
    elif fmt == OutputFormat.ELAN:
        return save_as_elan(predictions, output_path, fps, media_path=media_path, min_frames=min_frames)
    else:
        raise FormatError(f"Unknown output format: {fmt}")


def save_as_pt(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
) -> Path:
    """Save as PyTorch dict {video_name: tensor}."""
    output_path = Path(output_path)
    torch.save(predictions, output_path)
    return output_path


def _extract_segments_from_labels(labels: torch.Tensor, min_frames: int = 1) -> list[dict]:
    """Extract sign segments from a label tensor.

    Delegates to the BEGIN-aware :func:`postprocess.extract_segments` so that
    two adjacent signs separated only by a BEGIN(2) tag (with no OUT frame
    between them) are split into separate segments instead of being merged.
    Frame ranges are inclusive of both endpoints.
    """
    return [
        {"start_frame": int(start), "end_frame": int(end)}
        for start, end in extract_segments(labels, min_frames=min_frames)
    ]


def save_as_json(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fps: float = 25.0,
    min_frames: int = 1,
) -> Path:
    """Save as structured JSON with segments and timestamps."""
    output_path = Path(output_path)
    result = {}

    for video_name, labels in predictions.items():
        segments = _extract_segments_from_labels(labels, min_frames=min_frames)

        for seg in segments:
            # Exclusive end convention, matching save_as_elan's end_ms below:
            # end_frame is the inclusive last frame, so the segment ends at
            # (end_frame + 1) / fps.
            seg["start_sec"] = round(seg["start_frame"] / fps, 4)
            seg["end_sec"] = round((seg["end_frame"] + 1) / fps, 4)

        result[video_name] = {
            "fps": fps,
            "num_frames": len(labels),
            "segments": segments,
        }

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    return output_path


def save_as_elan(
    predictions: dict[str, torch.Tensor],
    output_path: Path,
    fps: float = 25.0,
    media_path: Path | str | None = None,
    min_frames: int = 1,
) -> Path:
    """Save as ELAN EAF XML file.

    Args:
        predictions: Dict mapping video name to label tensor.
        output_path: Path to save the EAF file.
        fps: Frames per second for time conversion.
        media_path: Optional path to the media file. If provided, a
            MEDIA_DESCRIPTOR is added so ELAN can open the video.
        min_frames: Discard segments shorter than this many frames.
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

    for video_name, labels in predictions.items():
        segments = _extract_segments_from_labels(labels, min_frames=min_frames)

        tier = SubElement(root, "TIER")
        tier.set("LINGUISTIC_TYPE_REF", "default-lt")
        tier.set("TIER_ID", f"{video_name}_segmentation")

        for seg_idx, seg in enumerate(segments):
            start_ms = int(seg["start_frame"] / fps * 1000)
            end_ms = int((seg["end_frame"] + 1) / fps * 1000)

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
            alignable.set("ANNOTATION_ID", f"a{video_name}_{seg_idx}")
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
