#!/usr/bin/env python3
"""Run segmentation + spotting on SR000.mp4 with Rachel + SignBank dicts.

Outputs top 10k matches per segment to tests/output_rachel/.
"""

import json
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

RACHEL_DICT = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/SignRepID/bsl_dicts/rachel.pt")
SIGNBANK_DICT = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/SignRepID/bsl_dicts/signbank.pt")

OUTPUT_DIR = Path(__file__).resolve().parent / "output_rachel"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 10_000


def main():
    t0 = time.time()

    # ------------------------------------------------------------------
    # Step 1: Segmentation
    # ------------------------------------------------------------------
    logger.info("=== Step 1: Segmentation ===")
    logger.info("Loading WiLoR H5: %s", H5_PATH)

    from sltk.segmentation.h5_loader import h5_to_features
    from sltk.segmentation.output import (
        save_as_elan as save_seg_elan,
    )
    from sltk.segmentation.output import (
        save_as_json as save_seg_json,
    )
    from sltk.segmentation.postprocess import extract_segments
    from sltk.segmentation.runner import get_runner

    features = h5_to_features(H5_PATH)
    logger.info("Features shape: %s", features.shape)

    runner = get_runner()
    labels = runner.predict(features, include_begin=True)
    logger.info(
        "Prediction done: %d frames, labels distribution: OUT=%d, IN=%d, BEGIN=%d",
        len(labels),
        (labels == 0).sum().item(),
        (labels == 1).sum().item(),
        (labels == 2).sum().item(),
    )

    raw_segments = extract_segments(labels)
    logger.info("Extracted %d segments", len(raw_segments))

    # Get video FPS for timestamps
    import cv2

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    logger.info(
        "Video FPS: %.2f, total frames: %d, H5 frames: %d",
        fps,
        total_video_frames,
        features.shape[0],
    )

    # Save segmentation outputs
    predictions = {"SR000_wilor": labels}
    save_seg_json(predictions, OUTPUT_DIR / "SR000_segmentation.json", fps=fps)
    save_seg_elan(
        predictions, OUTPUT_DIR / "SR000_segmentation.eaf", fps=fps, media_path=VIDEO_PATH
    )
    logger.info("Segmentation saved to %s", OUTPUT_DIR)

    # Build segment dicts for spotting
    segments_for_spotting = []
    for i, (start, end) in enumerate(raw_segments):
        start_ms = int(round(start / fps * 1000))
        end_ms = int(round(end / fps * 1000))
        segments_for_spotting.append(
            {
                "segment_id": i,
                "original_video_id": "SR000",
                "start_frame": start,
                "end_frame": end,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "start_timestamp": f"{start_ms // 60000:02d}:{(start_ms % 60000) // 1000:02d}.{start_ms % 1000:03d}",
                "end_timestamp": f"{end_ms // 60000:02d}:{(end_ms % 60000) // 1000:02d}.{end_ms % 1000:03d}",
            }
        )

    # Save segments JSON (intermediate)
    with open(OUTPUT_DIR / "SR000_segments.json", "w") as f:
        json.dump(segments_for_spotting, f, indent=2)
    logger.info("Saved %d segments to SR000_segments.json", len(segments_for_spotting))

    # ------------------------------------------------------------------
    # Step 2: Load dictionaries (Rachel + SignBank)
    # ------------------------------------------------------------------
    logger.info("=== Step 2: Loading Dictionaries ===")

    from sltk.embedding.pipeline import SignRepPipeline

    pipeline = SignRepPipeline(device="cuda", batch_size=16)

    dictionary = pipeline.load_dictionary(
        [str(RACHEL_DICT), str(SIGNBANK_DICT)],
        deduplicate=True,
    )
    logger.info("Combined dictionary: %d unique glosses", len(dictionary))

    # Clamp top_k to dictionary size
    effective_top_k = min(TOP_K, len(dictionary))
    logger.info("Using top_k=%d (dict size=%d)", effective_top_k, len(dictionary))

    # ------------------------------------------------------------------
    # Step 3: Extract continuous SignRep features from video
    # ------------------------------------------------------------------
    logger.info("=== Step 3: Continuous Feature Extraction ===")

    continuous = pipeline.extract_continuous(str(VIDEO_PATH), stride=4)
    logger.info(
        "Continuous features: %s windows, fps=%.2f, total_frames=%d",
        continuous.features.shape[0],
        continuous.fps,
        continuous.total_frames,
    )

    # Save continuous features for later reuse
    continuous.save_npz(OUTPUT_DIR / "SR000_continuous.npz")
    logger.info("Continuous features saved to SR000_continuous.npz")

    # ------------------------------------------------------------------
    # Step 4: Spotting
    # ------------------------------------------------------------------
    logger.info("=== Step 4: Spotting (top %d) ===", effective_top_k)

    result = pipeline.spot(
        features=continuous,
        segments=segments_for_spotting,
        dictionary=dictionary,
        top_k=effective_top_k,
        segment_pooling="max",
    )
    logger.info("Spotting complete: %d segment matches", len(result.segments))

    # ------------------------------------------------------------------
    # Step 5: Save results
    # ------------------------------------------------------------------
    logger.info("=== Step 5: Saving Results ===")

    # Save full JSON
    result.save_json(OUTPUT_DIR / "SR000_spotting_top10k.json")
    logger.info("Saved spotting JSON: %s", OUTPUT_DIR / "SR000_spotting_top10k.json")

    # Save ELAN file (only top 5 ranks for practicality in ELAN viewer)
    result.save_eaf(OUTPUT_DIR / "SR000_spotting_top5.eaf", media_path=VIDEO_PATH)
    logger.info("Saved spotting ELAN (top 5 tiers): %s", OUTPUT_DIR / "SR000_spotting_top5.eaf")

    # Save a compact summary CSV-like report
    with open(OUTPUT_DIR / "SR000_spotting_summary.txt", "w") as f:
        f.write(f"Video: {VIDEO_PATH}\n")
        f.write(f"Dictionary: Rachel ({RACHEL_DICT}) + SignBank ({SIGNBANK_DICT})\n")
        f.write(f"Dictionary size: {len(dictionary)} unique glosses\n")
        f.write(f"Segments found: {len(raw_segments)}\n")
        f.write(f"Top-K: {effective_top_k}\n")
        f.write("Segment pooling: max\n")
        f.write(f"Video FPS: {fps}\n\n")

        for seg in result.segments:
            f.write(
                f"--- Segment {seg.segment_id}: frames {seg.start_frame}-{seg.end_frame} "
                f"({seg.start_timestamp} - {seg.end_timestamp}) ---\n"
            )
            for g in seg.top_glosses[:10]:  # Show top 10 in summary
                f.write(
                    f"  Rank {g['rank']:>3}: {g['gloss']:<30s} score={g['similarity']:.4f} "
                    f"(src={g['source_dir']})\n"
                )
            if len(seg.top_glosses) > 10:
                f.write(f"  ... ({len(seg.top_glosses) - 10} more matches)\n")
            f.write("\n")

    logger.info("Saved summary: %s", OUTPUT_DIR / "SR000_spotting_summary.txt")

    elapsed = time.time() - t0
    logger.info("=== Done in %.1f seconds ===", elapsed)

    # Print quick overview
    print(f"\n{'='*60}")
    print("RESULTS OVERVIEW")
    print(f"{'='*60}")
    print(f"Video:       {VIDEO_PATH.name}")
    print(f"Segments:    {len(raw_segments)}")
    print(f"Dictionary:  {len(dictionary)} glosses (Rachel + SignBank)")
    print(f"Top-K:       {effective_top_k}")
    print(f"Time:        {elapsed:.1f}s")
    print(f"\nOutput files in {OUTPUT_DIR}/:")
    for p in sorted(OUTPUT_DIR.glob("SR000_*")):
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  {p.name:<40s} {size_mb:>8.2f} MB")
    print(f"{'='*60}")

    # Print top-1 for each segment
    print("\nTop-1 gloss per segment:")
    for seg in result.segments:
        if seg.top_glosses:
            g = seg.top_glosses[0]
            print(
                f"  Seg {seg.segment_id:>3}: {seg.start_timestamp}-{seg.end_timestamp} "
                f"-> {g['gloss']:<25s} ({g['similarity']:.4f})"
            )
        else:
            print(
                f"  Seg {seg.segment_id:>3}: {seg.start_timestamp}-{seg.end_timestamp} "
                f"-> (no matches)"
            )


if __name__ == "__main__":
    main()
