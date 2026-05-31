"""
ELAN .eaf file reading and writing.

ELAN is the standard annotation tool for sign language linguistics.
This module provides seamless import/export of SLTK data structures.

References:
    - ELAN: https://archive.mpi.nl/tla/elan
    - EAF format: https://www.mpi.nl/tools/elan/EAF_Annotation_Format_3.0_and_ELAN.pdf
"""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from sltk.data.core import Segment, SegmentList
from sltk.exceptions import FormatError, SLTKFileNotFoundError, ValidationError
from sltk.io.safe_write import (
    FileAlreadyExistsError,
    atomic_write_with_callback,
    backup_file,
    generate_export_path,
)

_logger = logging.getLogger(__name__)

# Use defusedxml for safe XML parsing (prevents XML bomb / billion laughs attacks).
# Falls back to stdlib with a warning if defusedxml is not installed.
try:
    from defusedxml import ElementTree as SafeET
    from defusedxml import minidom as safe_minidom
except ImportError:
    _logger.warning(
        "defusedxml is not installed. XML parsing will use stdlib xml.etree.ElementTree, "
        "which is vulnerable to XML bomb attacks. Install defusedxml: pip install defusedxml"
    )
    SafeET = ET  # type: ignore[assignment,misc]
    from xml.dom import minidom as safe_minidom  # type: ignore[no-redef]


def read_eaf(
    path: str | Path,
    tiers: list[str] | None = None,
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
        raise SLTKFileNotFoundError(str(path))

    tree = SafeET.parse(path)
    root = tree.getroot()

    # Build time slot mapping (ms -> seconds). ELAN permits TIME_SLOT entries
    # without a TIME_VALUE (unaligned slots); track those separately so we can
    # warn about annotations dropped because they reference an unaligned slot
    # rather than silently losing them (io-elan-5).
    time_slots: dict[str, float] = {}
    unaligned_slots: set[str] = set()
    for ts in root.findall(".//TIME_SLOT"):
        ts_id = ts.get("TIME_SLOT_ID")
        if not ts_id:
            continue
        ts_value = ts.get("TIME_VALUE")
        if ts_value:
            time_slots[ts_id] = int(ts_value) / 1000.0  # ms to seconds
        else:
            unaligned_slots.add(ts_id)

    # Resolve the time interval (start_sec, end_sec) for every annotation,
    # including REF_ANNOTATION (dependent) tiers whose interval is inherited
    # from the parent annotation chain (io-elan-1). Symbolic Association
    # children inherit the parent's full interval; Symbolic Subdivision
    # children split the parent interval evenly across siblings.
    annotation_spans = _resolve_annotation_spans(root, time_slots)

    # Counters for surfacing silent data loss as warnings.
    skipped_unaligned = 0  # annotation references a slot with no TIME_VALUE
    skipped_unresolved = 0  # annotation interval could not be resolved at all
    skipped_invalid = 0  # malformed (end < start) or otherwise unconstructable

    # Extract annotations
    segments = []
    for tier in root.findall(".//TIER"):
        tier_id = tier.get("TIER_ID")

        if tier_id is None:
            continue

        if tiers is not None and tier_id not in tiers:
            continue

        # Handle both time-aligned (ALIGNABLE_ANNOTATION) and dependent
        # (REF_ANNOTATION) annotations within this tier.
        for annotation in tier.findall(".//ALIGNABLE_ANNOTATION") + tier.findall(
            ".//REF_ANNOTATION"
        ):
            ann_id = annotation.get("ANNOTATION_ID")
            span = annotation_spans.get(ann_id) if ann_id else None

            if span is None:
                # Distinguish a missing/unaligned slot reference (recoverable
                # data loss to report) from a genuinely unresolvable annotation.
                if _references_unaligned_slot(annotation, unaligned_slots):
                    skipped_unaligned += 1
                else:
                    skipped_unresolved += 1
                continue

            start_sec, end_sec = span

            value_elem = annotation.find("ANNOTATION_VALUE")
            value = ""
            if value_elem is not None and value_elem.text:
                value = value_elem.text.strip()

            if not include_empty and not value:
                continue

            # Guard against malformed annotations (end < start) so one bad
            # entry does not abort the entire read (io-elan-3).
            if end_sec < start_sec:
                _logger.warning(
                    "Skipping annotation %s in tier '%s': end (%s) < start (%s)",
                    ann_id,
                    tier_id,
                    end_sec,
                    start_sec,
                )
                skipped_invalid += 1
                continue

            try:
                segments.append(
                    Segment(
                        start=start_sec,
                        end=end_sec,
                        label=value if value else None,
                        tier=tier_id,
                        metadata={
                            "annotation_id": ann_id,
                        },
                    )
                )
            except (ValueError, TypeError) as exc:
                # Skip individual unconstructable segments (e.g. NaN/inf times)
                # instead of failing the whole file.
                _logger.warning(
                    "Skipping invalid annotation %s in tier '%s': %s",
                    ann_id,
                    tier_id,
                    exc,
                )
                skipped_invalid += 1

    if skipped_unaligned:
        _logger.warning(
            "%d annotation(s) in %s were skipped because they reference "
            "unaligned time slots (TIME_SLOT without TIME_VALUE).",
            skipped_unaligned,
            path,
        )
    if skipped_unresolved:
        _logger.warning(
            "%d annotation(s) in %s were skipped because their time interval "
            "could not be resolved (missing/dangling references).",
            skipped_unresolved,
            path,
        )
    if skipped_invalid:
        _logger.warning(
            "%d malformed annotation(s) in %s were skipped during read.",
            skipped_invalid,
            path,
        )

    return SegmentList(segments)


def _references_unaligned_slot(annotation: ET.Element, unaligned_slots: set[str]) -> bool:
    """Return True if an ALIGNABLE_ANNOTATION points at an unaligned time slot."""
    ref1 = annotation.get("TIME_SLOT_REF1")
    ref2 = annotation.get("TIME_SLOT_REF2")
    return ref1 in unaligned_slots or ref2 in unaligned_slots


def _resolve_annotation_spans(
    root: ET.Element,
    time_slots: dict[str, float],
) -> dict[str, tuple[float, float]]:
    """
    Resolve the (start_sec, end_sec) interval for every annotation in the document.

    Time-aligned annotations (ALIGNABLE_ANNOTATION) take their interval directly
    from their referenced time slots. Dependent annotations (REF_ANNOTATION) on
    Symbolic Association / Symbolic Subdivision tiers do not carry time slots;
    their interval is inherited from the parent annotation referenced via
    ANNOTATION_REF. Symbolic Subdivision tiers may have multiple children sharing
    one parent, so the parent interval is distributed evenly across siblings (in
    document order) as a best-effort approximation.

    Args:
        root: Root ANNOTATION_DOCUMENT element.
        time_slots: Mapping of (aligned) TIME_SLOT_ID -> seconds.

    Returns:
        Mapping of ANNOTATION_ID -> (start_sec, end_sec). Annotations whose
        interval cannot be resolved are omitted.
    """
    spans: dict[str, tuple[float, float]] = {}

    # First pass: directly time-aligned annotations.
    for align in root.findall(".//ALIGNABLE_ANNOTATION"):
        ann_id = align.get("ANNOTATION_ID")
        ref1 = align.get("TIME_SLOT_REF1")
        ref2 = align.get("TIME_SLOT_REF2")
        if ann_id and ref1 in time_slots and ref2 in time_slots:
            spans[ann_id] = (time_slots[ref1], time_slots[ref2])

    # Collect REF_ANNOTATION elements and group children by their parent so we
    # can split a parent interval across Symbolic Subdivision siblings.
    ref_parent: dict[str, str] = {}  # ann_id -> parent ann_id
    children_of: dict[str, list[str]] = {}  # parent ann_id -> [child ann_id...]
    for ref in root.findall(".//REF_ANNOTATION"):
        ann_id = ref.get("ANNOTATION_ID")
        parent_id = ref.get("ANNOTATION_REF")
        if not ann_id or not parent_id:
            continue
        ref_parent[ann_id] = parent_id
        children_of.setdefault(parent_id, []).append(ann_id)

    def _resolve(ann_id: str, _seen: set[str]) -> tuple[float, float] | None:
        if ann_id in spans:
            return spans[ann_id]
        if ann_id in _seen:
            return None  # cycle guard for malformed reference chains
        _seen.add(ann_id)
        parent_id = ref_parent.get(ann_id)
        if parent_id is None:
            return None
        parent_span = _resolve(parent_id, _seen)
        if parent_span is None:
            return None
        siblings = children_of.get(parent_id, [ann_id])
        if len(siblings) <= 1:
            # Symbolic Association (1:1): inherit the parent's full interval.
            span = parent_span
        else:
            # Symbolic Subdivision: distribute the parent interval evenly.
            p_start, p_end = parent_span
            n = len(siblings)
            idx = siblings.index(ann_id)
            step = (p_end - p_start) / n
            span = (p_start + step * idx, p_start + step * (idx + 1))
        spans[ann_id] = span
        return span

    for ann_id in ref_parent:
        _resolve(ann_id, set())

    return spans


def write_eaf(
    segments: SegmentList,
    output_path: str | Path,
    video_path: str | Path | None = None,
    author: str = "SLTK",
    tier_types: dict[str, str] | None = None,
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
    # Emit a real UTC timestamp; the literal "+00:00" offset must match the
    # actual clock used, so take the time in UTC rather than naive local time.
    root.set("DATE", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"))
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
    time_slot_map: dict[float, str] = {}  # time_sec -> slot_id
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
        # Round (not truncate) to ms to avoid systematic off-by-one drift and
        # stay consistent with elan_roundtrip._sec_to_ms (io-elan-2).
        ts_elem.set("TIME_VALUE", str(round(time_sec * 1000)))  # seconds to ms

        slot_counter += 1

    # Group segments by tier
    tier_segments: dict[str, list[Segment]] = {}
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
    ling_type_elem = ET.SubElement(root, "LINGUISTIC_TYPE")
    ling_type_elem.set("GRAPHIC_REFERENCES", "false")
    ling_type_elem.set("LINGUISTIC_TYPE_ID", "default-lt")
    ling_type_elem.set("TIME_ALIGNABLE", "true")

    # Write with pretty formatting
    xml_str = ET.tostring(root, encoding="unicode")
    pretty_xml = safe_minidom.parseString(xml_str).toprettyxml(indent="    ")

    # Remove extra blank lines from minidom output
    lines = [line for line in pretty_xml.split("\n") if line.strip()]
    pretty_xml = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(pretty_xml)

    return output_path


def write_spotting_eaf(
    path: str | Path,
    segments: list[Any],
    top_k: int,
    media_path: str | Path | None = None,
    author: str = "sltk_spotter",
) -> Path:
    """Write gloss-spotting results to an ELAN EAF file with one tier per rank.

    Creates tiers Rank-1 through Rank-K, each containing the gloss name as the
    annotation value, plus matching Score-1 through Score-K tiers.

    Each segment is expected to expose ``start_ms``, ``end_ms``, ``segment_id``
    attributes and a ``top_glosses`` list of dicts with ``rank``, ``gloss`` and
    ``similarity`` keys (as produced by ``SpottingResult.segments``).

    Args:
        path: Output EAF file path.
        segments: Sequence of segment-match objects to emit.
        top_k: Number of rank tiers (Rank-1..Rank-K and Score-1..Score-K).
        media_path: Optional video path for MEDIA_DESCRIPTOR.
        author: Value for the document AUTHOR attribute.

    Returns:
        Path to the saved EAF file.
    """
    from xml.etree.ElementTree import Element, ElementTree, SubElement
    from xml.etree.ElementTree import indent as xml_indent

    path = Path(path)

    root = Element("ANNOTATION_DOCUMENT")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:noNamespaceSchemaLocation", "http://www.mpi.nl/tools/elan/EAFv3.0.xsd")
    root.set("AUTHOR", author)
    root.set("FORMAT", "3.0")

    header = SubElement(root, "HEADER")
    header.set("MEDIA_FILE", "")
    header.set("TIME_UNITS", "milliseconds")

    if media_path is not None:
        media_path = Path(media_path).resolve()
        md = SubElement(header, "MEDIA_DESCRIPTOR")
        md.set("MEDIA_URL", media_path.as_uri())
        ext = media_path.suffix.lower()
        mime = {
            ".mp4": "video/mp4",
            ".mov": "video/quicktime",
            ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska",
        }.get(ext, "video/mp4")
        md.set("MIME_TYPE", mime)
        try:
            rel = media_path.relative_to(path.resolve().parent)
            md.set("RELATIVE_MEDIA_URL", f"./{rel}")
        except ValueError:
            pass

    time_order = SubElement(root, "TIME_ORDER")

    # Create tier pairs: Rank-N and Score-N
    gloss_tiers = []
    score_tiers = []
    for rank in range(1, top_k + 1):
        gt = SubElement(root, "TIER")
        gt.set("LINGUISTIC_TYPE_REF", "default-lt")
        gt.set("TIER_ID", f"Rank-{rank}")
        gloss_tiers.append(gt)

        st = SubElement(root, "TIER")
        st.set("LINGUISTIC_TYPE_REF", "default-lt")
        st.set("TIER_ID", f"Score-{rank}")
        score_tiers.append(st)

    ts_id = 1
    for seg in segments:
        # One pair of time slots per segment, shared across all rank tiers
        ts_start_id = f"ts{ts_id}"
        ts_start = SubElement(time_order, "TIME_SLOT")
        ts_start.set("TIME_SLOT_ID", ts_start_id)
        ts_start.set("TIME_VALUE", str(seg.start_ms))
        ts_id += 1

        ts_end_id = f"ts{ts_id}"
        ts_end = SubElement(time_order, "TIME_SLOT")
        ts_end.set("TIME_SLOT_ID", ts_end_id)
        ts_end.set("TIME_VALUE", str(seg.end_ms))
        ts_id += 1

        for g in seg.top_glosses:
            rank = g["rank"]
            if rank > top_k:
                break

            # Gloss tier
            ann = SubElement(gloss_tiers[rank - 1], "ANNOTATION")
            aa = SubElement(ann, "ALIGNABLE_ANNOTATION")
            aa.set("ANNOTATION_ID", f"a_r{rank}_g_{seg.segment_id}")
            aa.set("TIME_SLOT_REF1", ts_start_id)
            aa.set("TIME_SLOT_REF2", ts_end_id)
            val = SubElement(aa, "ANNOTATION_VALUE")
            val.text = g["gloss"]

            # Score tier
            ann2 = SubElement(score_tiers[rank - 1], "ANNOTATION")
            aa2 = SubElement(ann2, "ALIGNABLE_ANNOTATION")
            aa2.set("ANNOTATION_ID", f"a_r{rank}_s_{seg.segment_id}")
            aa2.set("TIME_SLOT_REF1", ts_start_id)
            aa2.set("TIME_SLOT_REF2", ts_end_id)
            val2 = SubElement(aa2, "ANNOTATION_VALUE")
            val2.text = f"{g['similarity']:.4f}"

    lt = SubElement(root, "LINGUISTIC_TYPE")
    lt.set("LINGUISTIC_TYPE_ID", "default-lt")
    lt.set("TIME_ALIGNABLE", "true")
    lt.set("GRAPHIC_REFERENCES", "false")

    xml_indent(root)
    tree = ElementTree(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="unicode", xml_declaration=True)
    return path


def get_eaf_tiers(path: str | Path) -> list[str]:
    """
    Get list of tier names from an ELAN file without loading all annotations.

    Args:
        path: Path to .eaf file

    Returns:
        List of tier names
    """
    path = Path(path)
    tree = SafeET.parse(path)
    root = tree.getroot()

    tiers = []
    for tier in root.findall(".//TIER"):
        tier_id = tier.get("TIER_ID")
        if tier_id:
            tiers.append(tier_id)

    return tiers


def get_eaf_metadata(path: str | Path) -> dict[str, Any]:
    """
    Get metadata from an ELAN file.

    Args:
        path: Path to .eaf file

    Returns:
        Dictionary with metadata (author, date, media files, etc.)
    """
    path = Path(path)
    tree = SafeET.parse(path)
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


def add_tier_to_eaf(
    source_path: str | Path,
    segments: SegmentList,
    output_path: str | Path,
    tier_name: str = "AI_Segmentation",
    linguistic_type: str = "default-lt",
) -> Path:
    """
    Add a new tier to an existing ELAN file.

    This function reads an existing ELAN file, adds a new tier with the
    provided segments, and writes to a new output file. The original file
    is never modified.

    Args:
        source_path: Path to existing .eaf file
        segments: SegmentList with annotations to add as new tier
        output_path: Path for new .eaf file (must be different from source)
        tier_name: Name for the new tier (default: "AI_Segmentation")
        linguistic_type: Linguistic type reference for the tier

    Returns:
        Path to the created .eaf file

    Raises:
        SLTKFileNotFoundError: If source file doesn't exist
        ValueError: If output_path is same as source_path

    Example:
        >>> ai_segments = SegmentList([
        ...     Segment(0.5, 2.0, "SIGN_1", tier="AI_Segmentation"),
        ...     Segment(2.5, 4.0, "SIGN_2", tier="AI_Segmentation"),
        ... ])
        >>> add_tier_to_eaf(
        ...     "original.eaf",
        ...     ai_segments,
        ...     "original_with_ai.eaf",
        ...     tier_name="AI_Segmentation_20240101"
        ... )
    """
    source_path = Path(source_path)
    output_path = Path(output_path)

    if not source_path.exists():
        raise SLTKFileNotFoundError(str(source_path))

    # Prevent overwriting source file
    if source_path.resolve() == output_path.resolve():
        raise ValidationError(
            f"Output path cannot be the same as source path: {source_path}. "
            "Please specify a different output file to preserve the original."
        )

    # Parse existing file
    tree = SafeET.parse(source_path)
    root = tree.getroot()

    # Get existing time slots and find the highest slot number
    time_order = root.find(".//TIME_ORDER")
    if time_order is None:
        raise FormatError("Invalid ELAN file: missing TIME_ORDER element")

    existing_slots: dict[str, int] = {}  # slot_id -> time_ms
    max_slot_num = 0
    for ts in time_order.findall("TIME_SLOT"):
        ts_id = ts.get("TIME_SLOT_ID", "")
        ts_value = ts.get("TIME_VALUE")
        if ts_id and ts_value:
            existing_slots[ts_id] = int(ts_value)
            # Extract number from slot id like "ts123"
            if ts_id.startswith("ts"):
                try:
                    slot_num = int(ts_id[2:])
                    max_slot_num = max(max_slot_num, slot_num)
                except ValueError:
                    pass

    # Build reverse mapping: time_ms -> slot_id
    time_to_slot: dict[int, str] = {v: k for k, v in existing_slots.items()}

    # Find highest annotation ID
    max_ann_num = 0
    for ann in root.findall(".//ALIGNABLE_ANNOTATION"):
        ann_id = ann.get("ANNOTATION_ID", "")
        if ann_id.startswith("a"):
            try:
                ann_num = int(ann_id[1:])
                max_ann_num = max(max_ann_num, ann_num)
            except ValueError:
                pass

    # Collect new time slots needed and create them
    slot_counter = max_slot_num + 1
    new_time_slot_map: dict[int, str] = {}  # time_ms -> slot_id

    for seg in segments:
        # Round (not truncate) to ms for consistency with write_eaf and
        # elan_roundtrip._sec_to_ms, preventing 1ms slot-lookup mismatches
        # (io-elan-2).
        start_ms = round(seg.start * 1000)
        end_ms = round(seg.end * 1000)

        for time_ms in [start_ms, end_ms]:
            if time_ms not in time_to_slot and time_ms not in new_time_slot_map:
                slot_id = f"ts{slot_counter}"
                new_time_slot_map[time_ms] = slot_id

                ts_elem = ET.SubElement(time_order, "TIME_SLOT")
                ts_elem.set("TIME_SLOT_ID", slot_id)
                ts_elem.set("TIME_VALUE", str(time_ms))

                slot_counter += 1

    # Merge the slot mappings
    full_time_to_slot = {**time_to_slot, **new_time_slot_map}

    # Check if the tier already exists
    existing_tier_names = [t.get("TIER_ID") for t in root.findall(".//TIER")]
    if tier_name in existing_tier_names:
        # Generate unique name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tier_name = f"{tier_name}_{timestamp}"

    # Find the position to insert the new tier (after existing tiers, before LINGUISTIC_TYPE)
    tiers = root.findall(".//TIER")
    if tiers:
        insert_index = list(root).index(tiers[-1]) + 1
    else:
        # Insert after TIME_ORDER
        insert_index = list(root).index(time_order) + 1

    # Create new tier element
    tier_elem = ET.Element("TIER")
    tier_elem.set("LINGUISTIC_TYPE_REF", linguistic_type)
    tier_elem.set("TIER_ID", tier_name)

    # Add annotations to the tier
    annotation_counter = max_ann_num + 1
    for seg in sorted(segments, key=lambda s: s.start):
        # Round to ms here too so these lookups match the slots created above
        # (io-elan-2).
        start_ms = round(seg.start * 1000)
        end_ms = round(seg.end * 1000)

        ann_elem = ET.SubElement(tier_elem, "ANNOTATION")
        align_ann = ET.SubElement(ann_elem, "ALIGNABLE_ANNOTATION")
        align_ann.set("ANNOTATION_ID", f"a{annotation_counter}")
        align_ann.set("TIME_SLOT_REF1", full_time_to_slot[start_ms])
        align_ann.set("TIME_SLOT_REF2", full_time_to_slot[end_ms])

        value_elem = ET.SubElement(align_ann, "ANNOTATION_VALUE")
        value_elem.text = seg.label or ""

        annotation_counter += 1

    # Insert the tier at the correct position
    root.insert(insert_index, tier_elem)

    # Ensure the linguistic type exists
    ling_types = [lt.get("LINGUISTIC_TYPE_ID") for lt in root.findall(".//LINGUISTIC_TYPE")]
    if linguistic_type not in ling_types:
        # Find position for LINGUISTIC_TYPE (at the end, before any CONSTRAINT elements)
        constraints = root.findall(".//CONSTRAINT")
        if constraints:
            ling_insert_index = list(root).index(constraints[0])
        else:
            ling_insert_index = len(root)

        ling_type_elem = ET.Element("LINGUISTIC_TYPE")
        ling_type_elem.set("GRAPHIC_REFERENCES", "false")
        ling_type_elem.set("LINGUISTIC_TYPE_ID", linguistic_type)
        ling_type_elem.set("TIME_ALIGNABLE", "true")
        root.insert(ling_insert_index, ling_type_elem)

    # Write output file with pretty formatting
    output_path.parent.mkdir(parents=True, exist_ok=True)

    xml_str = ET.tostring(root, encoding="unicode")
    pretty_xml = safe_minidom.parseString(xml_str).toprettyxml(indent="    ")

    # Remove extra blank lines from minidom output
    lines = [line for line in pretty_xml.split("\n") if line.strip()]
    pretty_xml = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(pretty_xml)

    return output_path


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


# Alias for naming consistency
list_elan_tiers = get_eaf_tiers


def _generate_safe_output_path(source_path: Path, suffix: str = "AI") -> Path:
    """
    Generate a safe output path that doesn't overwrite the original file.

    Creates versioned filenames like: original_AI_v1.eaf, original_AI_v2.eaf, etc.

    Args:
        source_path: Original file path
        suffix: Suffix to add before version number

    Returns:
        New path that doesn't exist yet

    Raises:
        RuntimeError: If too many versions already exist (safety limit)
    """
    import re

    source_path = Path(source_path)
    parent = source_path.parent
    stem = source_path.stem

    # Remove existing version suffix if present (e.g., "_AI_v1" -> stem without it)
    version_pattern = rf"_{suffix}_v\d+$"
    clean_stem = re.sub(version_pattern, "", stem)

    version = 1
    while True:
        new_name = f"{clean_stem}_{suffix}_v{version}.eaf"
        new_path = parent / new_name
        if not new_path.exists():
            return new_path
        version += 1
        # Safety limit to prevent infinite loops
        if version > 10000:
            raise RuntimeError(f"Too many versions exist for {source_path}")


def _generate_default_tier_name() -> str:
    """Generate default tier name with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"AI_Segmentation_{timestamp}"


def _validate_eaf_xml(path: Path) -> bool:
    """
    Validate that an EAF file has valid XML structure.

    Args:
        path: Path to EAF file

    Returns:
        True if valid, False otherwise
    """
    try:
        tree = SafeET.parse(path)
        root = tree.getroot()
        # Check for required ELAN elements
        if root.tag != "ANNOTATION_DOCUMENT":
            return False
        if root.find(".//TIME_ORDER") is None:
            return False
        return True
    except ET.ParseError:
        return False
    except Exception:
        return False


def merge_tiers(
    source_eaf: str | Path,
    new_segments: SegmentList | list[Segment],
    tier_name: str | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """
    Merge new segments into an ELAN file, creating a new tier.

    This is a convenience wrapper around add_tier_to_eaf() that:
    - Automatically generates a unique output path if not provided
    - Generates a default tier name with timestamp if not provided
    - Assigns all segments to the specified tier

    SAFETY: This function NEVER overwrites the original file.

    Args:
        source_eaf: Path to existing .eaf file
        new_segments: Segments to add (tier attribute will be set to tier_name)
        tier_name: Name for the merged tier. If None, generates "AI_Segmentation_[timestamp]"
        output_path: Optional explicit output path. If None, generates versioned name.

    Returns:
        Path to the newly created .eaf file

    Raises:
        SLTKFileNotFoundError: If source file doesn't exist (this does NOT
            subclass the builtin FileNotFoundError; catch SLTKFileNotFoundError
            or its base SLTKIOError).
        FileExistsError: If explicit output_path already exists

    Example:
        >>> ai_segments = SegmentList([
        ...     Segment(0.0, 1.0, "HELLO"),
        ...     Segment(1.2, 2.0, "WORLD"),
        ... ])
        >>> new_file = merge_tiers("video.eaf", ai_segments, "AI_Predictions")
        >>> print(new_file)  # video_AI_v1.eaf
    """
    source_eaf = Path(source_eaf)

    if not source_eaf.exists():
        raise SLTKFileNotFoundError(str(source_eaf))

    # Generate tier name if not provided
    if tier_name is None:
        tier_name = _generate_default_tier_name()

    # Convert to SegmentList if needed
    if isinstance(new_segments, list):
        new_segments = SegmentList(new_segments)

    # Create segments with the unified tier name
    unified_segments = SegmentList(
        [
            Segment(
                start=seg.start,
                end=seg.end,
                label=seg.label,
                confidence=seg.confidence,
                tier=tier_name,
                metadata=seg.metadata.copy() if seg.metadata else {},
            )
            for seg in new_segments
        ]
    )

    # Determine output path
    if output_path is None:
        output_path = _generate_safe_output_path(source_eaf)
    else:
        output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(
                f"Output path {output_path} already exists. "
                "This function never overwrites files for safety."
            )
        # Also prevent overwriting source
        if output_path.resolve() == source_eaf.resolve():
            raise ValidationError(
                f"Output path cannot be the same as source path: {source_eaf}. "
                "Please specify a different output file to preserve the original."
            )

    return add_tier_to_eaf(
        source_path=source_eaf,
        segments=unified_segments,
        output_path=output_path,
        tier_name=tier_name,
    )


def get_eaf_tier_info(path: str | Path) -> list[dict[str, Any]]:
    """
    Get detailed information about tiers in an ELAN file.

    Args:
        path: Path to .eaf file

    Returns:
        List of dicts with tier information:
        - tier_id: Tier name
        - linguistic_type: Linguistic type reference
        - annotation_count: Number of annotations
        - parent_ref: Parent tier reference (if any)
        - participant: Participant attribute (if any)

    Example:
        >>> tier_info = get_eaf_tier_info("annotations.eaf")
        >>> for tier in tier_info:
        ...     print(f"{tier['tier_id']}: {tier['annotation_count']} annotations")
    """
    path = Path(path)

    if not path.exists():
        raise SLTKFileNotFoundError(str(path))

    tree = SafeET.parse(path)
    root = tree.getroot()

    tier_info = []
    for tier in root.findall(".//TIER"):
        tier_id = tier.get("TIER_ID")
        if tier_id:
            info = {
                "tier_id": tier_id,
                "linguistic_type": tier.get("LINGUISTIC_TYPE_REF"),
                "annotation_count": len(tier.findall(".//ALIGNABLE_ANNOTATION")),
                "parent_ref": tier.get("PARENT_REF"),
                "participant": tier.get("PARTICIPANT"),
            }
            tier_info.append(info)

    return tier_info


def safe_add_tier(
    eaf_path: str | Path,
    tier_name: str | None,
    segments: SegmentList | list[Segment],
    output_path: str | Path | None = None,
) -> Path:
    """
    Safely add a new tier with segments to an existing ELAN file.

    This is the recommended function for adding AI-generated segmentations.
    It provides maximum safety by:
    - NEVER overwriting the original file
    - Generating versioned output filenames automatically
    - Validating XML structure before and after modification
    - Generating default tier names with timestamps

    Args:
        eaf_path: Path to existing .eaf file
        tier_name: Name for the new tier. If None, generates "AI_Segmentation_[timestamp]"
        segments: Segments to add to the new tier
        output_path: Optional explicit output path. If None, generates versioned name.

    Returns:
        Path to the newly created .eaf file

    Raises:
        SLTKFileNotFoundError: If source file doesn't exist (this does NOT
            subclass the builtin FileNotFoundError; catch SLTKFileNotFoundError
            or its base SLTKIOError).
        FileExistsError: If explicit output_path already exists
        RuntimeError: If XML validation fails

    Example:
        >>> new_segments = SegmentList([
        ...     Segment(0.5, 1.2, "SIGN1"),
        ...     Segment(1.5, 2.0, "SIGN2"),
        ... ])
        >>> new_path = safe_add_tier("annotations.eaf", "AI_Predictions", new_segments)
        >>> print(new_path)  # annotations_AI_v1.eaf
    """
    eaf_path = Path(eaf_path)

    if not eaf_path.exists():
        raise SLTKFileNotFoundError(str(eaf_path))

    # Validate source file first
    if not _validate_eaf_xml(eaf_path):
        raise FormatError(f"Source EAF file has invalid XML structure: {eaf_path}")

    # Generate default tier name if not provided
    if tier_name is None:
        tier_name = _generate_default_tier_name()

    # Convert to SegmentList if needed
    if isinstance(segments, list):
        segments = SegmentList(segments)

    # Determine output path
    if output_path is None:
        output_path = _generate_safe_output_path(eaf_path)
    else:
        output_path = Path(output_path)
        if output_path.exists():
            raise FileExistsError(
                f"Output path {output_path} already exists. "
                "This function never overwrites files for safety."
            )

    # Use the core add_tier_to_eaf function
    result_path = add_tier_to_eaf(
        source_path=eaf_path,
        segments=segments,
        output_path=output_path,
        tier_name=tier_name,
    )

    # Validate the output file
    if not _validate_eaf_xml(result_path):
        # Remove invalid file
        result_path.unlink(missing_ok=True)
        raise FormatError("Generated EAF file failed XML validation")

    return result_path


# ============================================================================
# Safe ELAN Export Integration
# ============================================================================


def safe_write_eaf(
    segments: Any,  # SegmentList
    output_path: str | Path,
    video_path: str | Path | None = None,
    author: str = "SLTK",
    tier_types: dict[str, str] | None = None,
    overwrite: bool = False,
    auto_version: bool = True,
) -> Path:
    """
    Safely write segments to an ELAN .eaf file.

    Wraps the standard write_eaf function with safe write operations.
    By default, will auto-version if the file exists rather than failing.

    Args:
        segments: SegmentList to export
        output_path: Output .eaf file path
        video_path: Optional path to linked video file
        author: Author name for ELAN file metadata
        tier_types: Optional mapping of tier names to linguistic types
        overwrite: If True, allow overwriting existing files
        auto_version: If True and file exists (and not overwrite),
                     automatically create versioned file

    Returns:
        Path to created .eaf file

    Raises:
        FileExistsError: If file exists, overwrite=False, and auto_version=False

    Example:
        >>> safe_write_eaf(segments, "output.eaf", video_path="video.mp4")
        PosixPath('output.eaf')  # or 'output_v001.eaf' if original exists
    """
    output_path = Path(output_path)

    # Check if file exists and handle accordingly
    if output_path.exists() and not overwrite:
        if auto_version:
            # Generate versioned path
            output_path = generate_export_path(
                output_path,
                suffix="",
                timestamp=False,
                output_dir=output_path.parent,
            )
            # Actually use versioned naming
            stem = output_path.stem
            parent = output_path.parent
            ext = output_path.suffix

            version_pattern = re.compile(rf"^{re.escape(stem)}_v(\d{{3}}){re.escape(ext)}$")
            highest_version = 0
            for existing in parent.iterdir():
                match = version_pattern.match(existing.name)
                if match:
                    highest_version = max(highest_version, int(match.group(1)))

            next_version = highest_version + 1
            output_path = parent / f"{stem}_v{next_version:03d}{ext}"
            _logger.info(f"File exists, auto-versioning to: {output_path}")
        else:
            raise FileAlreadyExistsError(
                f"File already exists: {output_path}. "
                "Set overwrite=True to replace or auto_version=True for automatic versioning."
            )

    # Use atomic write with callback
    def _write(path: Path) -> None:
        write_eaf(segments, path, video_path=video_path, author=author, tier_types=tier_types)

    return atomic_write_with_callback(output_path, _write, overwrite=True)


def safe_add_tier_to_eaf(
    source_path: str | Path,
    segments: Any,  # SegmentList
    output_path: str | Path | None = None,
    tier_name: str = "AI_Segmentation",
    linguistic_type: str = "default-lt",
    backup_original: bool = True,
) -> dict[str, Path | None]:
    """
    Safely add a new tier to an existing ELAN file.

    Creates a new file with the added tier, never modifying the original.
    Optionally creates a backup of the original file.

    Args:
        source_path: Path to existing .eaf file
        segments: SegmentList with annotations to add as new tier
        output_path: Path for new .eaf file. If None, auto-generates path.
        tier_name: Name for the new tier
        linguistic_type: Linguistic type reference for the tier
        backup_original: Whether to create a backup of the source file

    Returns:
        Dictionary with paths: {"output": Path, "backup": Path | None}

    Example:
        >>> result = safe_add_tier_to_eaf(
        ...     "original.eaf",
        ...     ai_segments,
        ...     tier_name="AI_Predictions"
        ... )
        >>> print(result["output"])
        PosixPath('original_AI_20260202_143022.eaf')
    """
    source_path = Path(source_path)
    result: dict[str, Path | None] = {"output": None, "backup": None}

    # Create backup if requested
    if backup_original and source_path.exists():
        result["backup"] = backup_file(source_path)

    # Generate output path if not provided
    if output_path is None:
        output_path = generate_export_path(
            source_path,
            suffix="_AI",
            timestamp=True,
        )
    else:
        output_path = Path(output_path)

        # Ensure we don't overwrite the source
        if output_path.resolve() == source_path.resolve():
            output_path = generate_export_path(
                source_path,
                suffix="_AI",
                timestamp=True,
            )
            _logger.warning(f"Output path same as source, auto-generating: {output_path}")

        # Check if output exists
        if output_path.exists():
            output_path = generate_export_path(
                output_path,
                suffix="",
                timestamp=True,
            )

    # Perform the tier addition with atomic write
    def _add_tier(path: Path) -> None:
        add_tier_to_eaf(
            source_path,
            segments,
            path,
            tier_name=tier_name,
            linguistic_type=linguistic_type,
        )

    result["output"] = atomic_write_with_callback(output_path, _add_tier, overwrite=False)

    return result
