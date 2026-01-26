"""
ELAN .eaf file reading and writing.

ELAN is the standard annotation tool for sign language linguistics.
This module provides seamless import/export of VLTK data structures.

References:
    - ELAN: https://archive.mpi.nl/tla/elan
    - EAF format: https://www.mpi.nl/tools/elan/EAF_Annotation_Format_3.0_and_ELAN.pdf
"""

from pathlib import Path
from typing import Union, Optional, List, Dict, Any
from xml.etree import ElementTree as ET
from xml.dom import minidom
from datetime import datetime

from vltk.data.core import Segment, SegmentList


def read_eaf(
    path: Union[str, Path],
    tiers: Optional[List[str]] = None,
    include_empty: bool = False,
) -> SegmentList:
    """
    Read segments from an ELAN .eaf file.

    Args:
        path: Path to .eaf file
        tiers: Optional list of tier names to load. If None, loads all tiers.
        include_empty: Whether to include annotations with empty values

    Returns:
        SegmentList containing all annotations

    Example:
        >>> segments = read_eaf("annotations.eaf")
        >>> gloss_segments = segments.filter_by_tier("Gloss")
        >>> print(f"Found {len(gloss_segments)} glosses")
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"ELAN file not found: {path}")

    tree = ET.parse(path)
    root = tree.getroot()

    # Build time slot mapping (ms -> seconds)
    time_slots: Dict[str, float] = {}
    for ts in root.findall(".//TIME_SLOT"):
        ts_id = ts.get("TIME_SLOT_ID")
        ts_value = ts.get("TIME_VALUE")
        if ts_id and ts_value:
            time_slots[ts_id] = int(ts_value) / 1000.0  # ms to seconds

    # Extract annotations
    segments = []
    for tier in root.findall(".//TIER"):
        tier_id = tier.get("TIER_ID")

        if tier_id is None:
            continue

        if tiers is not None and tier_id not in tiers:
            continue

        # Handle alignable annotations (time-aligned)
        for annotation in tier.findall(".//ALIGNABLE_ANNOTATION"):
            start_slot = annotation.get("TIME_SLOT_REF1")
            end_slot = annotation.get("TIME_SLOT_REF2")

            if start_slot not in time_slots or end_slot not in time_slots:
                continue

            value_elem = annotation.find("ANNOTATION_VALUE")
            value = ""
            if value_elem is not None and value_elem.text:
                value = value_elem.text.strip()

            if not include_empty and not value:
                continue

            segments.append(
                Segment(
                    start=time_slots[start_slot],
                    end=time_slots[end_slot],
                    label=value if value else None,
                    tier=tier_id,
                    metadata={
                        "annotation_id": annotation.get("ANNOTATION_ID"),
                    },
                )
            )

    return SegmentList(segments)


def write_eaf(
    segments: SegmentList,
    output_path: Union[str, Path],
    video_path: Optional[Union[str, Path]] = None,
    author: str = "VLTK",
    tier_types: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Write segments to an ELAN .eaf file.

    Args:
        segments: SegmentList to export
        output_path: Output .eaf file path
        video_path: Optional path to linked video file
        author: Author name for ELAN file metadata
        tier_types: Optional mapping of tier names to linguistic types

    Returns:
        Path to created .eaf file

    Example:
        >>> segments = SegmentList([
        ...     Segment(0.0, 1.5, "HELLO", tier="Gloss"),
        ...     Segment(1.5, 3.0, "WORLD", tier="Gloss"),
        ... ])
        >>> write_eaf(segments, "output.eaf", video_path="source.mp4")
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create root element
    root = ET.Element("ANNOTATION_DOCUMENT")
    root.set("AUTHOR", author)
    root.set("DATE", datetime.now().strftime("%Y-%m-%dT%H:%M:%S+00:00"))
    root.set("FORMAT", "3.0")
    root.set("VERSION", "3.0")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set(
        "xsi:noNamespaceSchemaLocation",
        "http://www.mpi.nl/tools/elan/EAFv3.0.xsd",
    )

    # Add header
    header = ET.SubElement(root, "HEADER")
    header.set("MEDIA_FILE", "")
    header.set("TIME_UNITS", "milliseconds")

    if video_path is not None:
        video_path = Path(video_path)
        media_desc = ET.SubElement(header, "MEDIA_DESCRIPTOR")
        media_desc.set("MEDIA_URL", f"file:///{video_path.absolute()}")
        media_desc.set("MIME_TYPE", _get_mime_type(video_path))
        media_desc.set("RELATIVE_MEDIA_URL", f"./{video_path.name}")

    # Build time slots
    time_order = ET.SubElement(root, "TIME_ORDER")
    time_slot_map: Dict[float, str] = {}  # time_sec -> slot_id
    slot_counter = 1

    # Collect all unique times
    all_times = set()
    for seg in segments:
        all_times.add(seg.start)
        all_times.add(seg.end)

    for time_sec in sorted(all_times):
        slot_id = f"ts{slot_counter}"
        time_slot_map[time_sec] = slot_id

        ts_elem = ET.SubElement(time_order, "TIME_SLOT")
        ts_elem.set("TIME_SLOT_ID", slot_id)
        ts_elem.set("TIME_VALUE", str(int(time_sec * 1000)))  # seconds to ms

        slot_counter += 1

    # Group segments by tier
    tier_segments: Dict[str, List[Segment]] = {}
    for seg in segments:
        if seg.tier not in tier_segments:
            tier_segments[seg.tier] = []
        tier_segments[seg.tier].append(seg)

    # Create tiers and annotations
    annotation_counter = 1
    for tier_id, tier_segs in tier_segments.items():
        tier_elem = ET.SubElement(root, "TIER")
        ling_type = "default-lt"
        if tier_types and tier_id in tier_types:
            ling_type = tier_types[tier_id]
        tier_elem.set("LINGUISTIC_TYPE_REF", ling_type)
        tier_elem.set("TIER_ID", tier_id)

        for seg in sorted(tier_segs, key=lambda s: s.start):
            ann_elem = ET.SubElement(tier_elem, "ANNOTATION")
            align_ann = ET.SubElement(ann_elem, "ALIGNABLE_ANNOTATION")
            align_ann.set("ANNOTATION_ID", f"a{annotation_counter}")
            align_ann.set("TIME_SLOT_REF1", time_slot_map[seg.start])
            align_ann.set("TIME_SLOT_REF2", time_slot_map[seg.end])

            value_elem = ET.SubElement(align_ann, "ANNOTATION_VALUE")
            value_elem.text = seg.label or ""

            annotation_counter += 1

    # Add linguistic type
    ling_type = ET.SubElement(root, "LINGUISTIC_TYPE")
    ling_type.set("GRAPHIC_REFERENCES", "false")
    ling_type.set("LINGUISTIC_TYPE_ID", "default-lt")
    ling_type.set("TIME_ALIGNABLE", "true")

    # Write with pretty formatting
    xml_str = ET.tostring(root, encoding="unicode")
    pretty_xml = minidom.parseString(xml_str).toprettyxml(indent="    ")

    # Remove extra blank lines from minidom output
    lines = [line for line in pretty_xml.split("\n") if line.strip()]
    pretty_xml = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(pretty_xml)

    return output_path


def get_eaf_tiers(path: Union[str, Path]) -> List[str]:
    """
    Get list of tier names from an ELAN file without loading all annotations.

    Args:
        path: Path to .eaf file

    Returns:
        List of tier names
    """
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()

    tiers = []
    for tier in root.findall(".//TIER"):
        tier_id = tier.get("TIER_ID")
        if tier_id:
            tiers.append(tier_id)

    return tiers


def get_eaf_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Get metadata from an ELAN file.

    Args:
        path: Path to .eaf file

    Returns:
        Dictionary with metadata (author, date, media files, etc.)
    """
    path = Path(path)
    tree = ET.parse(path)
    root = tree.getroot()

    metadata = {
        "author": root.get("AUTHOR"),
        "date": root.get("DATE"),
        "format": root.get("FORMAT"),
        "version": root.get("VERSION"),
        "tiers": get_eaf_tiers(path),
        "media_files": [],
    }

    # Get linked media files
    for media_desc in root.findall(".//MEDIA_DESCRIPTOR"):
        metadata["media_files"].append(
            {
                "url": media_desc.get("MEDIA_URL"),
                "mime_type": media_desc.get("MIME_TYPE"),
                "relative_url": media_desc.get("RELATIVE_MEDIA_URL"),
            }
        )

    return metadata


def _get_mime_type(path: Path) -> str:
    """Get MIME type from file extension."""
    suffix = path.suffix.lower()
    mime_types = {
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".wav": "audio/x-wav",
        ".mp3": "audio/mpeg",
    }
    return mime_types.get(suffix, "video/mp4")
