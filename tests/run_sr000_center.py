#!/usr/bin/env python3
"""Spot SR000 with merged (<100ms) segments, Rachel dict, center-frames, top-5."""

import json
import logging
import sys
import time
from pathlib import Path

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

VIDEO_PATH = Path("/mnt/fast/nobackup/scratch4weeks/oc00271/signBT2-0_copy/REF/SR_REF/SR000.mp4")
UPDATED_RACHEL_DIR = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/UPDATE_RACH_DICT/")
SEGMENTS_JSON = Path(__file__).resolve().parent / "output_rachel" / "SR000_segments.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "output_rachel"

TOP_K = 5
MIN_DURATION_MS = 100


def _ts(ms):
    return f"{ms // 60000:02d}:{(ms % 60000) // 1000:02d}.{ms % 1000:03d}"


def merge_short_segments(segments, min_duration_ms):
    merged = [dict(s) for s in segments]
    changed = True
    while changed:
        changed = False
        shortest_idx = None
        shortest_dur = min_duration_ms
        for i, seg in enumerate(merged):
            dur = seg["end_ms"] - seg["start_ms"]
            if dur < shortest_dur:
                shortest_dur = dur
                shortest_idx = i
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

    result = []
    for i, seg in enumerate(merged):
        ms_s, ms_e = seg["start_ms"], seg["end_ms"]
        result.append(
            {
                "segment_id": i,
                "original_video_id": "SR000",
                "start_frame": seg["start_frame"],
                "end_frame": seg["end_frame"],
                "start_ms": ms_s,
                "end_ms": ms_e,
                "start_timestamp": _ts(ms_s),
                "end_timestamp": _ts(ms_e),
            }
        )
    return result


def main():
    t0 = time.time()

    # --- Load and merge segments ---
    with open(SEGMENTS_JSON) as f:
        original = json.load(f)
    logger.info("Original: %d segments", len(original))

    segments = merge_short_segments(original, MIN_DURATION_MS)
    logger.info("After merge (<100ms): %d segments", len(segments))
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

    with open(OUTPUT_DIR / "SR000_segments_merged100.json", "w") as f:
        json.dump(segments, f, indent=2)

    # --- Load pipeline and Rachel dictionary ---
    from vltk.embedding.pipeline import SignRepPipeline

    pipeline = SignRepPipeline(device="cuda", batch_size=16)
    dictionary = pipeline.load_dictionary(
        [str(UPDATED_RACHEL_DIR)],
        deduplicate=True,
    )
    logger.info("Rachel dictionary: %d glosses", len(dictionary))

    # --- Spot using center frames ---
    logger.info("Spotting with center frames, top-%d ...", TOP_K)
    result = pipeline.spot_segments(
        video_path=VIDEO_PATH,
        segments=segments,
        dictionary=dictionary,
        top_k=TOP_K,
        video_id="SR000",
    )

    # --- Save JSON ---
    result.save_json(OUTPUT_DIR / "SR000_center_rachel_top5.json")

    # --- Print and save report ---
    lines = []
    lines.append("SR000.mp4 — Center-Frame Spotting (Rachel Dictionary)")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Video:       SR000.mp4 (60fps, 384 frames, 6.4s)")
    lines.append(f"Dictionary:  Updated Rachel ({len(dictionary):,} glosses)")
    lines.append("Method:      Center frames (16f window centered on segment)")
    lines.append(f"Merge:       Segments < {MIN_DURATION_MS}ms merged with nearest neighbor")
    lines.append(f"Original:    {len(original)} segments -> {len(segments)} after merge")
    lines.append(f"Top-K:       {TOP_K}")
    lines.append("")

    # Sentence
    sentence = []
    for seg in result.segments:
        if seg.top_glosses:
            sentence.append(seg.top_glosses[0]["gloss"])
        else:
            sentence.append("???")
    lines.append(f"Top-1 sentence: {' | '.join(sentence)}")
    lines.append("")
    lines.append("")

    # Per-segment detail
    for seg in result.segments:
        ms_dur = seg.end_ms - seg.start_ms
        nf = seg.end_frame - seg.start_frame + 1
        lines.append(f"Segment {seg.segment_id}")
        lines.append(
            f"  Time: {seg.start_timestamp} - {seg.end_timestamp}  |  "
            f"Frames: {seg.start_frame}-{seg.end_frame} ({nf}f, {ms_dur}ms)"
        )
        lines.append(f"  {'─' * 60}")
        lines.append(f"  {'Rank':<6s}{'Gloss':<40s}{'Score':>8s}")
        lines.append(f"  {'─' * 60}")
        for g in seg.top_glosses[:TOP_K]:
            lines.append(f"  {g['rank']:>4d}  {g['gloss']:<40s}{g['similarity']:>8.4f}")
        lines.append("")
        lines.append("")

    report = "\n".join(lines)

    with open(OUTPUT_DIR / "SR000_center_rachel_top5.txt", "w") as f:
        f.write(report)

    print(report)

    elapsed = time.time() - t0
    logger.info("Done in %.1f seconds", elapsed)


if __name__ == "__main__":
    main()
