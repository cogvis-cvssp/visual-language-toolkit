#!/usr/bin/env python3
"""Spot BF06n_clip.mov using segments from EAF, both dicts, center frames, top-5."""

import json
import logging
import sys
import time
from pathlib import Path
from xml.etree.ElementTree import parse as parse_xml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VIDEO_PATH = FIXTURES / "BF06n_clip.mov"
SEGMENTS_EAF = FIXTURES / "BF06n_clip_segments.eaf"

UPDATED_RACHEL_DIR = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/UPDATE_RACH_DICT/")
SIGNBANK_DIR = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/FEATSSB/signbank_feats/Videos/")

TOP_K = 5
MIN_DURATION_MS = 100
FPS = 25.0


def _ts(ms):
    return f"{ms // 60000:02d}:{(ms % 60000) // 1000:02d}.{ms % 1000:03d}"


def parse_eaf_segments(eaf_path):
    """Parse segments from an ELAN EAF file."""
    tree = parse_xml(eaf_path)
    root = tree.getroot()

    # Build time slot map
    ts_map = {}
    for ts in root.findall(".//TIME_SLOT"):
        ts_map[ts.get("TIME_SLOT_ID")] = int(ts.get("TIME_VALUE"))

    # Parse annotations from first tier
    segments = []
    tier = root.find(".//TIER")
    if tier is None:
        raise ValueError(f"No TIER found in {eaf_path}")

    for ann in tier.findall(".//ALIGNABLE_ANNOTATION"):
        start_ms = ts_map[ann.get("TIME_SLOT_REF1")]
        end_ms = ts_map[ann.get("TIME_SLOT_REF2")]
        start_frame = int(round(start_ms / 1000 * FPS))
        end_frame = int(round(end_ms / 1000 * FPS))
        segments.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_frame": start_frame,
                "end_frame": end_frame,
            }
        )

    # Sort and number
    segments.sort(key=lambda s: s["start_ms"])
    for i, seg in enumerate(segments):
        seg["segment_id"] = i
        seg["original_video_id"] = "BF06n_clip"
        seg["start_timestamp"] = _ts(seg["start_ms"])
        seg["end_timestamp"] = _ts(seg["end_ms"])

    return segments


def merge_short_segments(segments, min_duration_ms):
    """Merge segments shorter than min_duration_ms with nearest neighbor."""
    merged = [dict(s) for s in segments]
    changed = True
    while changed:
        changed = False
        shortest_idx, shortest_dur = None, min_duration_ms
        for i, seg in enumerate(merged):
            dur = seg["end_ms"] - seg["start_ms"]
            if dur < shortest_dur:
                shortest_dur, shortest_idx = dur, i
        if shortest_idx is None:
            break
        i = shortest_idx
        best_j, best_gap = None, float("inf")
        if i > 0:
            gap = merged[i]["start_ms"] - merged[i - 1]["end_ms"]
            if gap < best_gap:
                best_gap, best_j = gap, i - 1
        if i < len(merged) - 1:
            gap = merged[i + 1]["start_ms"] - merged[i]["end_ms"]
            if gap < best_gap:
                best_gap, best_j = gap, i + 1
        if best_j is not None:
            j_min, j_max = min(i, best_j), max(i, best_j)
            a, b = merged[j_min], merged[j_max]
            logger.info(
                "  Merge: [%s-%s] (%dms) + [%s-%s] (%dms) gap=%dms",
                _ts(a["start_ms"]),
                _ts(a["end_ms"]),
                a["end_ms"] - a["start_ms"],
                _ts(b["start_ms"]),
                _ts(b["end_ms"]),
                b["end_ms"] - b["start_ms"],
                best_gap,
            )
            merged[j_min] = {
                "start_frame": a["start_frame"],
                "end_frame": b["end_frame"],
                "start_ms": a["start_ms"],
                "end_ms": b["end_ms"],
            }
            merged.pop(j_max)
            changed = True

    for i, seg in enumerate(merged):
        seg["segment_id"] = i
        seg["original_video_id"] = "BF06n_clip"
        seg["start_timestamp"] = _ts(seg["start_ms"])
        seg["end_timestamp"] = _ts(seg["end_ms"])
    return merged


def main():
    t0 = time.time()

    # --- Parse and merge segments ---
    logger.info("=== Parsing segments from EAF ===")
    original = parse_eaf_segments(SEGMENTS_EAF)
    logger.info("Parsed %d segments from %s", len(original), SEGMENTS_EAF.name)
    for seg in original:
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        marker = " ***" if dur < MIN_DURATION_MS else ""
        logger.info(
            "  Seg %2d: %s-%s  %4dms  %2df%s",
            seg["segment_id"],
            seg["start_timestamp"],
            seg["end_timestamp"],
            dur,
            nf,
            marker,
        )

    segments = merge_short_segments(original, MIN_DURATION_MS)
    logger.info("After merge (<%dms): %d segments", MIN_DURATION_MS, len(segments))
    for seg in segments:
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        logger.info(
            "  Seg %2d: %s-%s  %4dms  %2df",
            seg["segment_id"],
            seg["start_timestamp"],
            seg["end_timestamp"],
            dur,
            nf,
        )

    # --- Load pipeline and dictionaries ---
    logger.info("=== Loading pipeline and dictionaries ===")
    from vltk.embedding.pipeline import SignRepPipeline

    pipeline = SignRepPipeline(device="cuda", batch_size=16)

    # Rachel+SB combined
    dict_both = pipeline.load_dictionary(
        [str(UPDATED_RACHEL_DIR), str(SIGNBANK_DIR)],
        deduplicate=True,
    )
    logger.info("Rachel+SB dictionary: %d glosses", len(dict_both))

    # SB-only
    dict_sb = pipeline.load_dictionary(
        [str(SIGNBANK_DIR)],
        deduplicate=True,
    )
    logger.info("SB-only dictionary: %d glosses", len(dict_sb))

    # --- Spot: Rachel+SB ---
    logger.info("=== Spotting: Rachel+SB, center frames, top-%d ===", TOP_K)
    result_both = pipeline.spot_segments(
        video_path=VIDEO_PATH,
        segments=segments,
        dictionary=dict_both,
        top_k=TOP_K,
        video_id="BF06n_clip",
    )

    # --- Spot: SB-only ---
    logger.info("=== Spotting: SB-only, center frames, top-%d ===", TOP_K)
    result_sb = pipeline.spot_segments(
        video_path=VIDEO_PATH,
        segments=segments,
        dictionary=dict_sb,
        top_k=TOP_K,
        video_id="BF06n_clip",
    )

    # --- Save JSON ---
    result_both.save_json(FIXTURES / "BF06n_clip_spotting.json")
    logger.info("Saved spotting JSON: %s", FIXTURES / "BF06n_clip_spotting.json")

    # --- Save EAF with both dicts side by side ---
    # We'll build a custom EAF with Rachel+SB and SB-only tiers
    save_combined_eaf(
        result_both,
        result_sb,
        segments,
        FIXTURES / "BF06n_clip_spotted.eaf",
        VIDEO_PATH,
    )
    logger.info("Saved spotted EAF: %s", FIXTURES / "BF06n_clip_spotted.eaf")

    # --- Print report ---
    print()
    print("BF06n_clip.mov — Spotting Results")
    print("=" * 80)
    print(f"Video:       BF06n_clip.mov ({FPS:.0f}fps, 351 frames, 14.0s)")
    print(f"Rachel+SB:   {len(dict_both):,} glosses  |  SB-only: {len(dict_sb):,} glosses")
    print("Method:      Center frames (16f window)")
    print(
        f"Segments:    {len(original)} original -> {len(segments)} after merge (<{MIN_DURATION_MS}ms)"
    )
    print(f"Top-K:       {TOP_K}")
    print()

    for si in range(len(segments)):
        seg = segments[si]
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        print(f"Segment {si}")
        print(
            f"  {seg['start_timestamp']} - {seg['end_timestamp']}  |  "
            f"Frames {seg['start_frame']}-{seg['end_frame']} ({nf}f, {dur}ms)"
        )
        print(f"  {'─' * 70}")
        print(f"  {'Rank':<6s}{'Rachel+SB':<38s}{'SignBank':<38s}")
        print(f"  {'─' * 70}")

        seg_rsb = result_both.segments[si]
        seg_sb = result_sb.segments[si]
        for rank in range(TOP_K):
            rsb_g = seg_rsb.top_glosses[rank] if rank < len(seg_rsb.top_glosses) else None
            sb_g = seg_sb.top_glosses[rank] if rank < len(seg_sb.top_glosses) else None
            rsb_str = f"{rsb_g['gloss']:<28s} {rsb_g['similarity']:.4f}" if rsb_g else ""
            sb_str = f"{sb_g['gloss']:<28s} {sb_g['similarity']:.4f}" if sb_g else ""
            print(f"  {rank+1:>4d}  {rsb_str:<38s}{sb_str}")
        print()

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.1f}s")


def save_combined_eaf(result_both, result_sb, segments, output_path, video_path):
    """Save a combined EAF with Rachel+SB and SB-only tiers."""
    from xml.etree.ElementTree import Element, ElementTree, SubElement
    from xml.etree.ElementTree import indent as xml_indent

    top_k = TOP_K

    root = Element("ANNOTATION_DOCUMENT")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:noNamespaceSchemaLocation", "http://www.mpi.nl/tools/elan/EAFv3.0.xsd")
    root.set("AUTHOR", "vltk_spotter")
    root.set("FORMAT", "3.0")

    header = SubElement(root, "HEADER")
    header.set("MEDIA_FILE", "")
    header.set("TIME_UNITS", "milliseconds")

    if video_path:
        vp = Path(video_path).resolve()
        md = SubElement(header, "MEDIA_DESCRIPTOR")
        md.set("MEDIA_URL", vp.as_uri())
        md.set("MIME_TYPE", "video/quicktime")
        try:
            rel = vp.relative_to(Path(output_path).resolve().parent)
            md.set("RELATIVE_MEDIA_URL", f"./{rel}")
        except ValueError:
            pass

    time_order = SubElement(root, "TIME_ORDER")

    # Create tiers: Rachel+SB Rank-N, SB Rank-N, plus score tiers
    rsb_gloss_tiers = []
    rsb_score_tiers = []
    sb_gloss_tiers = []
    sb_score_tiers = []

    for rank in range(1, top_k + 1):
        t = SubElement(root, "TIER")
        t.set("LINGUISTIC_TYPE_REF", "default-lt")
        t.set("TIER_ID", f"Rachel+SB Rank-{rank}")
        rsb_gloss_tiers.append(t)

        t = SubElement(root, "TIER")
        t.set("LINGUISTIC_TYPE_REF", "default-lt")
        t.set("TIER_ID", f"Rachel+SB Score-{rank}")
        rsb_score_tiers.append(t)

    for rank in range(1, top_k + 1):
        t = SubElement(root, "TIER")
        t.set("LINGUISTIC_TYPE_REF", "default-lt")
        t.set("TIER_ID", f"SB Rank-{rank}")
        sb_gloss_tiers.append(t)

        t = SubElement(root, "TIER")
        t.set("LINGUISTIC_TYPE_REF", "default-lt")
        t.set("TIER_ID", f"SB Score-{rank}")
        sb_score_tiers.append(t)

    ts_id = 1
    for si in range(len(segments)):
        seg_rsb = result_both.segments[si]
        seg_sb = result_sb.segments[si]

        ts_start_id = f"ts{ts_id}"
        ts_s = SubElement(time_order, "TIME_SLOT")
        ts_s.set("TIME_SLOT_ID", ts_start_id)
        ts_s.set("TIME_VALUE", str(seg_rsb.start_ms))
        ts_id += 1

        ts_end_id = f"ts{ts_id}"
        ts_e = SubElement(time_order, "TIME_SLOT")
        ts_e.set("TIME_SLOT_ID", ts_end_id)
        ts_e.set("TIME_VALUE", str(seg_rsb.end_ms))
        ts_id += 1

        # Rachel+SB tiers
        for g in seg_rsb.top_glosses[:top_k]:
            rank = g["rank"]
            ann = SubElement(rsb_gloss_tiers[rank - 1], "ANNOTATION")
            aa = SubElement(ann, "ALIGNABLE_ANNOTATION")
            aa.set("ANNOTATION_ID", f"a_rsb_r{rank}_g_{si}")
            aa.set("TIME_SLOT_REF1", ts_start_id)
            aa.set("TIME_SLOT_REF2", ts_end_id)
            SubElement(aa, "ANNOTATION_VALUE").text = g["gloss"]

            ann2 = SubElement(rsb_score_tiers[rank - 1], "ANNOTATION")
            aa2 = SubElement(ann2, "ALIGNABLE_ANNOTATION")
            aa2.set("ANNOTATION_ID", f"a_rsb_r{rank}_s_{si}")
            aa2.set("TIME_SLOT_REF1", ts_start_id)
            aa2.set("TIME_SLOT_REF2", ts_end_id)
            SubElement(aa2, "ANNOTATION_VALUE").text = f"{g['similarity']:.4f}"

        # SB tiers
        for g in seg_sb.top_glosses[:top_k]:
            rank = g["rank"]
            ann = SubElement(sb_gloss_tiers[rank - 1], "ANNOTATION")
            aa = SubElement(ann, "ALIGNABLE_ANNOTATION")
            aa.set("ANNOTATION_ID", f"a_sb_r{rank}_g_{si}")
            aa.set("TIME_SLOT_REF1", ts_start_id)
            aa.set("TIME_SLOT_REF2", ts_end_id)
            SubElement(aa, "ANNOTATION_VALUE").text = g["gloss"]

            ann2 = SubElement(sb_score_tiers[rank - 1], "ANNOTATION")
            aa2 = SubElement(ann2, "ALIGNABLE_ANNOTATION")
            aa2.set("ANNOTATION_ID", f"a_sb_r{rank}_s_{si}")
            aa2.set("TIME_SLOT_REF1", ts_start_id)
            aa2.set("TIME_SLOT_REF2", ts_end_id)
            SubElement(aa2, "ANNOTATION_VALUE").text = f"{g['similarity']:.4f}"

    lt = SubElement(root, "LINGUISTIC_TYPE")
    lt.set("LINGUISTIC_TYPE_ID", "default-lt")
    lt.set("TIME_ALIGNABLE", "true")
    lt.set("GRAPHIC_REFERENCES", "false")

    xml_indent(root)
    tree = ElementTree(root)
    tree.write(str(output_path), encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    main()
