#!/usr/bin/env python3
"""Re-run spotting on SR000 with merged short segments (<500ms).

Merges short segments with their nearest neighbor iteratively until
all segments are >= 500ms, then spots using all pooling methods
against both dictionary configurations.
"""

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

VIDEO_PATH = Path("/mnt/fast/nobackup/scratch4weeks/oc00271/signBT2-0_copy/REF/SR_REF/SR000.mp4")
H5_PATH = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/signbt2/REF/SR_REF/SR000_wilor.h5")

UPDATED_RACHEL_DIR = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/UPDATE_RACH_DICT/")
SIGNBANK_DIR = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/FEATSSB/signbank_feats/Videos/")

CONTINUOUS_NPZ = Path(__file__).resolve().parent / "output_rachel" / "SR000_continuous.npz"
SEGMENTS_JSON = Path(__file__).resolve().parent / "output_rachel" / "SR000_segments.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "output_rachel"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 10
FPS = 60.0


# ---------------------------------------------------------------------------
# Segment merging
# ---------------------------------------------------------------------------


def merge_short_segments(segments, min_duration_ms=500, fps=60.0):
    """Merge segments shorter than min_duration_ms with nearest neighbor.

    Iteratively finds the shortest segment under the threshold and merges
    it with whichever adjacent segment has the smallest gap. The merged
    segment spans from the earlier start to the later end (including gap).
    Repeats until all segments >= min_duration_ms.
    """
    merged = [dict(s) for s in segments]

    changed = True
    iteration = 0
    while changed:
        changed = False
        # Find shortest segment under threshold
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
        # Find closest adjacent neighbor by gap
        best_j = None
        best_gap = float("inf")

        if i > 0:
            gap = merged[i]["start_ms"] - merged[i - 1]["end_ms"]
            if gap < best_gap:
                best_gap = gap
                best_j = i - 1

        if i < len(merged) - 1:
            gap = merged[i + 1]["start_ms"] - merged[i]["end_ms"]
            if gap < best_gap:
                best_gap = gap
                best_j = i + 1

        if best_j is not None:
            j_min, j_max = min(i, best_j), max(i, best_j)
            new_seg = {
                "start_frame": merged[j_min]["start_frame"],
                "end_frame": merged[j_max]["end_frame"],
                "start_ms": merged[j_min]["start_ms"],
                "end_ms": merged[j_max]["end_ms"],
            }
            old_a = merged[j_min]
            old_b = merged[j_max]
            dur_a = old_a["end_ms"] - old_a["start_ms"]
            dur_b = old_b["end_ms"] - old_b["start_ms"]
            new_dur = new_seg["end_ms"] - new_seg["start_ms"]
            logger.info(
                "  Merge iter %d: [%s-%s] (%dms) + [%s-%s] (%dms) gap=%dms -> [%s-%s] (%dms)",
                iteration,
                _ts(old_a["start_ms"]),
                _ts(old_a["end_ms"]),
                dur_a,
                _ts(old_b["start_ms"]),
                _ts(old_b["end_ms"]),
                dur_b,
                best_gap,
                _ts(new_seg["start_ms"]),
                _ts(new_seg["end_ms"]),
                new_dur,
            )
            merged[j_min] = new_seg
            merged.pop(j_max)
            changed = True
            iteration += 1

    # Re-number and add metadata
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


def _ts(ms):
    """Format milliseconds as MM:SS.mmm"""
    return f"{ms // 60000:02d}:{(ms % 60000) // 1000:02d}.{ms % 1000:03d}"


# ---------------------------------------------------------------------------
# Spotting helpers
# ---------------------------------------------------------------------------


def run_spotting_continuous(pipeline, continuous, segments, dictionary, method, top_k):
    """Run continuous feature spotting with given pooling method."""
    return pipeline.spot(
        features=continuous,
        segments=segments,
        dictionary=dictionary,
        top_k=top_k,
        segment_pooling=method,
    )


def run_spotting_center(pipeline, video_path, segments, dictionary, top_k):
    """Run center-frames spotting."""
    return pipeline.spot_segments(
        video_path=video_path,
        segments=segments,
        dictionary=dictionary,
        top_k=top_k,
        video_id="SR000",
    )


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------


def generate_comparison_report(results_dict, merged_segments, original_segments, output_path):
    """Generate method comparison report similar to previous format."""
    lines = []
    lines.append("SR000.mp4 — Sign Spotting (Merged Segments) Comparison Report")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Video:      SR000.mp4 ({FPS:.0f}fps, 384 frames, 6.4s)")
    lines.append(f"Original:   {len(original_segments)} segments (BIO segmentation)")
    lines.append(f"Merged:     {len(merged_segments)} segments (min 500ms)")
    lines.append(f"Top-K:      {TOP_K}")
    lines.append("")
    lines.append("Dictionaries:")
    n_rsb = results_dict.get(
        ("rachel+sb", "max"), results_dict[list(results_dict.keys())[0]]
    ).metadata.get("dictionary_size", "?")
    n_sb = "?"
    for key in results_dict:
        if key[0] == "sb-only":
            n_sb = results_dict[key].metadata.get("dictionary_size", "?")
            break
    lines.append(f"  Rachel+SB:  Updated Rachel + SignBank ({n_rsb:,} unique glosses)")
    lines.append(f"  SB-only:    SignBank only ({n_sb:,} glosses)")
    lines.append("")
    lines.append("Pooling methods:")
    lines.append("  Max     — max similarity across overlapping windows per segment")
    lines.append("  Mean    — mean similarity across overlapping windows")
    lines.append("  Softmax — softmax-weighted similarity (temperature=0.1)")
    lines.append("  Center  — single 16-frame center crop per segment")
    lines.append("")
    lines.append("")

    # --- Merge trace ---
    lines.append("SEGMENT MERGE TRACE")
    lines.append("=" * 80)
    lines.append("")
    for i, seg in enumerate(original_segments):
        dur = seg["end_ms"] - seg["start_ms"]
        marker = " ***" if dur < 500 else ""
        lines.append(
            f"  Original Seg {i:>2}: {seg['start_timestamp']}-{seg['end_timestamp']} "
            f"({dur:>4}ms, {seg['end_frame']-seg['start_frame']+1:>2}f){marker}"
        )
    lines.append("")
    lines.append("  After merging (< 500ms with nearest neighbor):")
    for i, seg in enumerate(merged_segments):
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        lines.append(
            f"  Merged Seg {i:>2}: {seg['start_timestamp']}-{seg['end_timestamp']} "
            f"({dur:>4}ms, {nf:>2}f)"
        )
    lines.append("")
    lines.append("")

    # --- Spotted sentences ---
    lines.append("SPOTTED SENTENCES (top-1 per segment)")
    lines.append("=" * 80)
    lines.append("")
    method_labels = {
        ("rachel+sb", "max"): "Rachel+SB Max",
        ("rachel+sb", "mean"): "Rachel+SB Mean",
        ("rachel+sb", "softmax_weighted"): "Rachel+SB Softmax",
        ("rachel+sb", "center"): "Rachel+SB Center",
        ("sb-only", "max"): "SB-only Max",
        ("sb-only", "mean"): "SB-only Mean",
        ("sb-only", "softmax_weighted"): "SB-only Softmax",
        ("sb-only", "center"): "SB-only Center",
    }
    for key, label in method_labels.items():
        if key not in results_dict:
            continue
        result = results_dict[key]
        sentence = []
        for seg in result.segments:
            if seg.top_glosses:
                sentence.append(seg.top_glosses[0]["gloss"])
            else:
                sentence.append("???")
        lines.append(f"  {label:>22s}:  {'  '.join(sentence)}")
    lines.append("")
    lines.append("")

    # --- Per-segment detail ---
    lines.append("PER-SEGMENT DETAIL")
    lines.append("=" * 80)
    lines.append("")
    n_segs = len(merged_segments)
    for si in range(n_segs):
        seg = merged_segments[si]
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        lines.append(
            f"  Seg {si:>2} | {seg['start_timestamp']}-{seg['end_timestamp']} | "
            f"{nf} frames ({dur}ms)"
        )
        lines.append(f"         |{'Rachel+SB':>42s}{'SB-only':>28s}")
        for method in ["max", "mean", "softmax_weighted", "center"]:
            rsb_key = ("rachel+sb", method)
            sb_key = ("sb-only", method)
            method_name = {
                "max": "Max",
                "mean": "Mean",
                "softmax_weighted": "Softmax",
                "center": "Center",
            }[method]

            rsb_gloss, rsb_score = "???", 0.0
            sb_gloss, sb_score = "???", 0.0

            if rsb_key in results_dict:
                rsb_seg = results_dict[rsb_key].segments[si]
                if rsb_seg.top_glosses:
                    rsb_gloss = rsb_seg.top_glosses[0]["gloss"]
                    rsb_score = rsb_seg.top_glosses[0]["similarity"]
            if sb_key in results_dict:
                sb_seg = results_dict[sb_key].segments[si]
                if sb_seg.top_glosses:
                    sb_gloss = sb_seg.top_glosses[0]["gloss"]
                    sb_score = sb_seg.top_glosses[0]["similarity"]

            lines.append(
                f"         |{method_name:>18s}  {rsb_gloss:<22s} {rsb_score:.4f}    "
                f"{sb_gloss:<22s} {sb_score:.4f}"
            )
        lines.append("")

    # --- Score statistics ---
    lines.append("")
    lines.append("SCORE STATISTICS (Top-1 similarity)")
    lines.append("=" * 80)
    lines.append("")
    for key, label in method_labels.items():
        if key not in results_dict:
            continue
        result = results_dict[key]
        scores = []
        for seg in result.segments:
            if seg.top_glosses:
                scores.append(seg.top_glosses[0]["similarity"])
        if scores:
            dict_size = result.metadata.get("dictionary_size", "?")
            lines.append(
                f"  {label:<26s} (dict={dict_size:>5})  "
                f"mean={np.mean(scores):.4f}  min={min(scores):.4f}  max={max(scores):.4f}"
            )
    lines.append("")
    lines.append("")

    # --- Predictions side by side ---
    lines.append("PREDICTIONS (Top-10, Rachel+SB vs SB-only, Max pooling)")
    lines.append("=" * 80)
    lines.append("")
    rsb_max = results_dict.get(("rachel+sb", "max"))
    sb_max = results_dict.get(("sb-only", "max"))
    if rsb_max and sb_max:
        for si in range(n_segs):
            seg = merged_segments[si]
            dur = seg["end_ms"] - seg["start_ms"]
            nf = seg["end_frame"] - seg["start_frame"] + 1
            lines.append(f"Segment {si}")
            lines.append(
                f"  Time: {seg['start_timestamp']} - {seg['end_timestamp']}  |  "
                f"Frames: {seg['start_frame']}-{seg['end_frame']} ({nf}f, {dur}ms)"
            )
            lines.append(f"  {'─' * 88}")
            lines.append(f"  {'Rank':<6s}{'Rachel+SB':<42s}{'SignBank':<42s}")
            lines.append(f"  {'─' * 88}")
            rsb_seg = rsb_max.segments[si]
            sb_seg = sb_max.segments[si]
            for rank in range(TOP_K):
                rsb_g = rsb_seg.top_glosses[rank] if rank < len(rsb_seg.top_glosses) else None
                sb_g = sb_seg.top_glosses[rank] if rank < len(sb_seg.top_glosses) else None
                rsb_str = f"{rsb_g['gloss']:<30s} {rsb_g['similarity']:.4f}" if rsb_g else ""
                sb_str = f"{sb_g['gloss']:<30s} {sb_g['similarity']:.4f}" if sb_g else ""
                lines.append(f"  {rank+1:>4d}  {rsb_str:<42s}{sb_str}")
            lines.append("")
            lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    logger.info("Report saved to %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # Step 1: Load and merge segments
    # ------------------------------------------------------------------
    logger.info("=== Step 1: Load and merge segments ===")

    with open(SEGMENTS_JSON) as f:
        original_segments = json.load(f)
    logger.info("Original: %d segments", len(original_segments))

    for seg in original_segments:
        dur = seg["end_ms"] - seg["start_ms"]
        logger.info(
            "  Seg %2d: %s-%s  %4dms  %s",
            seg["segment_id"],
            seg["start_timestamp"],
            seg["end_timestamp"],
            dur,
            "SHORT" if dur < 500 else "OK",
        )

    logger.info("Merging segments shorter than 500ms...")
    merged_segments = merge_short_segments(original_segments, min_duration_ms=500, fps=FPS)
    logger.info("After merging: %d segments", len(merged_segments))

    for seg in merged_segments:
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        logger.info(
            "  Seg %2d: %s-%s  %4dms  %df",
            seg["segment_id"],
            seg["start_timestamp"],
            seg["end_timestamp"],
            dur,
            nf,
        )

    # Save merged segments
    with open(OUTPUT_DIR / "SR000_segments_merged.json", "w") as f:
        json.dump(merged_segments, f, indent=2)

    # ------------------------------------------------------------------
    # Step 2: Load pipeline and dictionaries
    # ------------------------------------------------------------------
    logger.info("=== Step 2: Load pipeline and dictionaries ===")

    from sltk.embedding.pipeline import SEGMENT_LENGTH, ContinuousResult, SignRepPipeline

    pipeline = SignRepPipeline(device="cuda", batch_size=16)

    # Rachel+SB combined
    dict_rsb = pipeline.load_dictionary(
        [str(UPDATED_RACHEL_DIR), str(SIGNBANK_DIR)],
        deduplicate=True,
    )
    logger.info("Rachel+SB dictionary: %d glosses", len(dict_rsb))

    # SB-only
    dict_sb = pipeline.load_dictionary(
        [str(SIGNBANK_DIR)],
        deduplicate=True,
    )
    logger.info("SB-only dictionary: %d glosses", len(dict_sb))

    # ------------------------------------------------------------------
    # Step 3: Load pre-extracted continuous features
    # ------------------------------------------------------------------
    logger.info("=== Step 3: Load continuous features ===")
    data = np.load(str(CONTINUOUS_NPZ), allow_pickle=True)
    continuous = ContinuousResult(
        features=data["features"].astype(np.float32),
        active_probs=(
            data["active_probs"].astype(np.float32)
            if "active_probs" in data
            else np.ones(len(data["features"]), dtype=np.float32)
        ),
        frame_indices=data["frame_indices"].astype(np.int64),
        fps=float(data["fps"]),
        total_frames=int(data["total_frames"]),
        stride=int(data["stride"]),
    )
    logger.info(
        "Continuous features: %d windows, fps=%.0f", continuous.features.shape[0], continuous.fps
    )

    # ------------------------------------------------------------------
    # Step 4: Run all spotting methods
    # ------------------------------------------------------------------
    logger.info("=== Step 4: Spotting (all methods, both dicts) ===")

    results = {}
    methods_continuous = ["max", "mean", "softmax_weighted"]

    for dict_name, dictionary in [("rachel+sb", dict_rsb), ("sb-only", dict_sb)]:
        for method in methods_continuous:
            key = (dict_name, method)
            logger.info("  Running %s / %s ...", dict_name, method)
            results[key] = run_spotting_continuous(
                pipeline, continuous, merged_segments, dictionary, method, TOP_K
            )
            top1 = " | ".join(
                seg.top_glosses[0]["gloss"] if seg.top_glosses else "?"
                for seg in results[key].segments
            )
            logger.info("    Top-1: %s", top1)

        # Center frames
        key = (dict_name, "center")
        logger.info("  Running %s / center_frames ...", dict_name)
        results[key] = run_spotting_center(pipeline, VIDEO_PATH, merged_segments, dictionary, TOP_K)
        top1 = " | ".join(
            seg.top_glosses[0]["gloss"] if seg.top_glosses else "?" for seg in results[key].segments
        )
        logger.info("    Top-1: %s", top1)

    # ------------------------------------------------------------------
    # Step 5: Save individual JSON results
    # ------------------------------------------------------------------
    logger.info("=== Step 5: Save results ===")

    for (dict_name, method), result in results.items():
        fname = f"SR000_merged_{dict_name.replace('+', '')}_{method}.json"
        result.save_json(OUTPUT_DIR / fname)
        logger.info("  Saved %s", fname)

    # ------------------------------------------------------------------
    # Step 6: Generate comparison report
    # ------------------------------------------------------------------
    logger.info("=== Step 6: Generate report ===")

    generate_comparison_report(
        results, merged_segments, original_segments, OUTPUT_DIR / "SR000_merged_comparison.txt"
    )

    elapsed = time.time() - t0
    logger.info("=== Done in %.1f seconds ===", elapsed)

    # Summary
    print(f"\n{'='*60}")
    print("MERGED SEGMENTS SPOTTING COMPLETE")
    print(f"{'='*60}")
    print(f"Original segments: {len(original_segments)}")
    print(f"Merged segments:   {len(merged_segments)} (min 500ms)")
    print(f"Time: {elapsed:.1f}s")
    print()
    for seg in merged_segments:
        dur = seg["end_ms"] - seg["start_ms"]
        nf = seg["end_frame"] - seg["start_frame"] + 1
        print(
            f"  Seg {seg['segment_id']:>2}: {seg['start_timestamp']}-{seg['end_timestamp']}  "
            f"{dur:>4}ms  {nf:>3}f"
        )
    print()
    print("Top-1 (Rachel+SB Max):")
    rsb_max = results[("rachel+sb", "max")]
    for seg in rsb_max.segments:
        if seg.top_glosses:
            g = seg.top_glosses[0]
            print(
                f"  Seg {seg.segment_id:>2}: {seg.start_timestamp}-{seg.end_timestamp}  "
                f"-> {g['gloss']:<25s} ({g['similarity']:.4f})"
            )
    print()
    print("Top-1 (SB-only Max):")
    sb_max = results[("sb-only", "max")]
    for seg in sb_max.segments:
        if seg.top_glosses:
            g = seg.top_glosses[0]
            print(
                f"  Seg {seg.segment_id:>2}: {seg.start_timestamp}-{seg.end_timestamp}  "
                f"-> {g['gloss']:<25s} ({g['similarity']:.4f})"
            )
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
