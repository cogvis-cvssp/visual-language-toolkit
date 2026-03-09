#!/usr/bin/env python3
"""Extract SignRep features for missing Rachel glosses and build consolidated .pt file.

Strategy:
1. Find missing glosses (mp4s in RachelSignData not in UPDATE_RACH_DICT)
2. Bulk-copy missing mp4s to fast local scratch (avoids slow network I/O during extraction)
3. Extract features from local copies
4. Build consolidated .pt from ALL .npz files
"""

import logging
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

RACHEL_SOURCE = Path("/vol/research/datasets/multiview/RachelSignData")
UPDATE_RACH_DICT = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/UPDATE_RACH_DICT")
LOCAL_CACHE = Path("/mnt/fast/nobackup/scratch4weeks/ef0036/rachel_missing_mp4s")
OUTPUT_PT = UPDATE_RACH_DICT / "rachel_updated.pt"


def find_missing_mp4s():
    """Find mp4 files in RachelSignData that don't have corresponding .npz in UPDATE_RACH_DICT."""
    existing_stems = {p.stem for p in UPDATE_RACH_DICT.glob("*.npz")}
    logger.info("Existing .npz files: %d", len(existing_stems))

    all_mp4s = sorted(RACHEL_SOURCE.glob("*/glosses/*.mp4"))
    logger.info("Total source mp4 files: %d", len(all_mp4s))

    missing = [mp4 for mp4 in all_mp4s if mp4.stem not in existing_stems]

    # Filter out numeric-only and sentence-like stems
    filtered = []
    for mp4 in missing:
        stem = mp4.stem
        if re.match(r"^\d+$", stem):
            continue
        if " " in stem:
            continue
        filtered.append(mp4)

    # Deduplicate: same stem in multiple captures -> keep latest
    stem_to_mp4 = {}
    for mp4 in filtered:
        stem = mp4.stem
        if stem not in stem_to_mp4 or mp4 > stem_to_mp4[stem]:
            stem_to_mp4[stem] = mp4

    deduped = sorted(stem_to_mp4.values(), key=lambda p: p.stem)
    logger.info("Missing (after dedup/filter): %d glosses", len(deduped))
    return deduped


def copy_to_local(missing_mp4s):
    """Bulk-copy missing mp4s to local fast scratch using parallel threads."""
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)

    to_copy = []
    for mp4 in missing_mp4s:
        local = LOCAL_CACHE / mp4.name
        if not local.exists():
            to_copy.append((mp4, local))

    if not to_copy:
        logger.info("All %d mp4s already cached locally", len(missing_mp4s))
        return

    logger.info(
        "Copying %d mp4s to local scratch (%d already cached)...",
        len(to_copy),
        len(missing_mp4s) - len(to_copy),
    )

    def _copy(args):
        src, dst = args
        shutil.copy2(str(src), str(dst))
        return dst.name

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name in pool.map(_copy, to_copy):
            done += 1
            if done % 500 == 0:
                elapsed = time.time() - t0
                logger.info("  Copied %d/%d (%.1f/s)", done, len(to_copy), done / elapsed)

    elapsed = time.time() - t0
    logger.info(
        "Copy done: %d files in %.1fs (%.1f/s)", len(to_copy), elapsed, len(to_copy) / elapsed
    )


def extract_missing(missing_mp4s):
    """Extract SignRep features from locally cached mp4s."""
    from vltk.embedding.pipeline import SignRepPipeline

    pipeline = SignRepPipeline(device="cuda", batch_size=16)

    succeeded = 0
    failed = 0
    skipped = 0
    t0 = time.time()

    for i, mp4 in enumerate(missing_mp4s):
        stem = mp4.stem
        out_path = UPDATE_RACH_DICT / f"{stem}.npz"
        local_mp4 = LOCAL_CACHE / mp4.name

        if out_path.exists():
            skipped += 1
            continue

        video_path = str(local_mp4) if local_mp4.exists() else str(mp4)

        try:
            # stride=8 since pool_middle only uses center window anyway
            result = pipeline.extract_dictionary(video_path, method="middle", stride=8)
            result.save_npz(out_path)
            succeeded += 1
        except Exception as e:
            logger.warning("Failed %s: %s", stem, e)
            failed += 1

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            actual = succeeded + failed
            rate = actual / elapsed if elapsed > 0 else 0
            remaining = (len(missing_mp4s) - i - 1) / rate if rate > 0 else 0
            logger.info(
                "Progress: %d/%d (%.1f/s, ~%.0fs remaining) | ok=%d fail=%d skip=%d",
                i + 1,
                len(missing_mp4s),
                rate,
                remaining,
                succeeded,
                failed,
                skipped,
            )

    elapsed = time.time() - t0
    logger.info(
        "Extraction done: %d succeeded, %d failed, %d skipped in %.1fs",
        succeeded,
        failed,
        skipped,
        elapsed,
    )
    return succeeded, failed


def build_consolidated_pt():
    """Load ALL .npz files in UPDATE_RACH_DICT, deduplicate, build .pt."""
    from vltk.embedding.pipeline import parse_gloss_name

    npz_files = sorted(UPDATE_RACH_DICT.glob("*.npz"))
    logger.info("Total .npz files: %d", len(npz_files))

    features_list = []
    filenames_list = []
    seen_glosses = {}

    for npz_path in npz_files:
        try:
            data = np.load(str(npz_path), allow_pickle=True)
        except Exception as e:
            logger.warning("Cannot load %s: %s", npz_path.name, e)
            continue

        feat = None
        for key in ("best_latent", "best_feature", "features"):
            if key in data:
                feat = data[key]
                break
        if feat is None:
            logger.warning("No feature key in %s", npz_path.name)
            continue

        if feat.ndim > 1:
            feat = feat.mean(axis=0)

        gloss_name = parse_gloss_name(npz_path.stem)

        if gloss_name in seen_glosses:
            idx = seen_glosses[gloss_name]
            features_list[idx] = feat
            filenames_list[idx] = npz_path.stem
        else:
            seen_glosses[gloss_name] = len(features_list)
            features_list.append(feat)
            filenames_list.append(npz_path.stem)

    logger.info("Unique glosses: %d (from %d npz files)", len(seen_glosses), len(npz_files))

    features = np.stack(features_list, axis=0).astype(np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    features = features / norms

    features_tensor = torch.from_numpy(features)

    pt_data = {
        "features": features_tensor,
        "filenames": filenames_list,
        "source_dir": "UPDATE_RACH_DICT_merged",
    }

    torch.save(pt_data, str(OUTPUT_PT))
    logger.info(
        "Saved %s: %d glosses, shape %s (%.1f MB)",
        OUTPUT_PT.name,
        len(filenames_list),
        features_tensor.shape,
        OUTPUT_PT.stat().st_size / 1e6,
    )

    return len(filenames_list)


def main():
    t0 = time.time()

    # Step 1: Find missing glosses
    logger.info("=== Step 1: Finding missing glosses ===")
    missing = find_missing_mp4s()

    if missing:
        # Step 2: Bulk copy to fast local scratch
        logger.info("=== Step 2: Copying %d mp4s to local scratch ===", len(missing))
        copy_to_local(missing)

        # Step 3: Extract features from local copies
        logger.info("=== Step 3: Extracting features ===")
        ok, fail = extract_missing(missing)
    else:
        logger.info("No missing glosses to extract!")

    # Step 4: Build consolidated .pt
    logger.info("=== Step 4: Building consolidated .pt ===")
    total = build_consolidated_pt()

    elapsed = time.time() - t0
    logger.info("All done in %.1fs. Total glosses in .pt: %d", elapsed, total)


if __name__ == "__main__":
    main()
