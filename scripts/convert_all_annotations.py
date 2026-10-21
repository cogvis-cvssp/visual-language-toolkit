#!/usr/bin/env python3
"""
Batch convert all annotations to unified format.

This script processes all Phase 1 datasets and converts their
annotations to the SLTK unified annotation format.

Usage:
    python scripts/convert_all_annotations.py
    python scripts/convert_all_annotations.py --dataset bslcp
    python scripts/convert_all_annotations.py --output /custom/output/path
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from sltk.config import DATASET_PATHS, get_config
from sltk.io.converters import convert_dataset, ConversionResult
from sltk.io.annotations import generate_manifest


# Phase 1 datasets with their source configurations
PHASE1_DATASETS: Dict[str, Dict[str, Any]] = {
    "bslcp": {
        "source_format": "elan",
        "source_subdir": "",  # Root contains .eaf files
        "tier_mapping": {
            "RH-IDgloss": "gloss-rh",
            "LH-IDgloss": "gloss-lh",
            "Sign Boundaries": "sign-boundary",
            "mouthing": "mouthing",
            "Mouthing": "mouthing",
        },
    },
    "bobsl": {
        "source_format": "bobsl",
        "source_subdir": "bobsl-v1-release",
        # Additional annotation sources for BOBSL
        "subtitles_subdir": "subtitles/audio-aligned",
        "mouthings_path": "spottings/mouthings.json",
        "dict_spottings_path": "spottings/dict_spottings.json",
    },
    "how2sign": {
        "source_format": "how2sign_csv",
        "source_subdir": "metadata",
    },
    "asl_citizen": {
        "source_format": "asl_citizen_csv",
        "source_subdir": "",
    },
    "asldict": {
        "source_format": "asldict_json",
        "source_subdir": "",
    },
    "ms_asl": {
        "source_format": "msasl_json",
        "source_subdir": "",
    },
    "wlasl": {
        "source_format": "wlasl_json",
        "source_subdir": "",
    },
    "bslzone": {
        "source_format": "bslzone",
        "source_subdir": "",
    },
    "ytsl_25": {
        "source_format": "ytsl_tsv",
        "source_subdir": "",
    },
    "yt_asl": {
        "source_format": "vtt",
        "source_subdir": "subtitles",
    },
    "csl_daily": {
        "source_format": "csl_daily_json",
        "source_subdir": "",
    },
}


def convert_all(
    output_root: Path,
    datasets: Optional[List[str]] = None,
    dry_run: bool = False,
    verbose: bool = True,
) -> Dict[str, ConversionResult]:
    """
    Convert all datasets to unified annotation format.

    Args:
        output_root: Root directory for unified annotations
        datasets: Optional list of dataset names to convert (default: all)
        dry_run: If True, only print what would be done
        verbose: Print progress information

    Returns:
        Dictionary mapping dataset names to ConversionResult
    """
    config = get_config()
    results: Dict[str, ConversionResult] = {}

    # Determine which datasets to process
    if datasets:
        to_process = {k: v for k, v in PHASE1_DATASETS.items() if k in datasets}
    else:
        to_process = PHASE1_DATASETS

    if verbose:
        print(f"Converting {len(to_process)} datasets...")
        print(f"Output root: {output_root}")
        print()

    for dataset_name, dataset_config in to_process.items():
        # Get source path
        dataset_info = config.get_dataset_info(dataset_name)
        if not dataset_info:
            if verbose:
                print(f"[SKIP] {dataset_name}: No path configuration found")
            continue

        source_root = dataset_info["root"]
        source_subdir = dataset_config.get("source_subdir", "")
        source_dir = source_root / source_subdir if source_subdir else source_root

        if not source_dir.exists():
            if verbose:
                print(f"[SKIP] {dataset_name}: Source not found: {source_dir}")
            continue

        output_dir = output_root / dataset_name

        if verbose:
            print(f"[{dataset_name}]")
            print(f"  Source: {source_dir}")
            print(f"  Output: {output_dir}")
            print(f"  Format: {dataset_config['source_format']}")

        if dry_run:
            print("  (dry run - skipping)")
            continue

        # Run conversion
        start_time = time.time()
        try:
            # Build additional kwargs for specific datasets
            extra_kwargs = {}

            # BOBSL needs extra annotation paths
            if dataset_name == "bobsl":
                # Subtitles subdirectory
                subtitles_subdir = dataset_config.get("subtitles_subdir")
                if subtitles_subdir:
                    extra_kwargs["subtitles_dir"] = source_dir / subtitles_subdir

                # Mouthings JSON
                mouthings_rel = dataset_config.get("mouthings_path")
                if mouthings_rel:
                    mouthings_path = source_dir / mouthings_rel
                    if mouthings_path.exists():
                        extra_kwargs["mouthings_path"] = mouthings_path
                        if verbose:
                            print(f"  Mouthings: {mouthings_path}")

                # Dict spottings JSON
                dict_spottings_rel = dataset_config.get("dict_spottings_path")
                if dict_spottings_rel:
                    dict_spottings_path = source_dir / dict_spottings_rel
                    if dict_spottings_path.exists():
                        extra_kwargs["dict_spottings_path"] = dict_spottings_path
                        if verbose:
                            print(f"  Dict spottings: {dict_spottings_path}")

            result = convert_dataset(
                dataset=dataset_name,
                source_dir=source_dir,
                output_dir=output_dir,
                source_format=dataset_config["source_format"],
                **extra_kwargs,
            )
            results[dataset_name] = result

            if verbose:
                print(f"  Files: {result.files_created}")
                print(f"  Time: {result.duration_sec:.2f}s")
                if result.errors:
                    print(f"  Errors: {len(result.errors)}")

            # Generate manifest
            if result.files_created > 0:
                tier_mapping = dataset_config.get("tier_mapping")
                manifest = generate_manifest(
                    annotation_dir=output_dir,
                    dataset=dataset_name,
                    source_format=dataset_config["source_format"],
                    tier_mapping=tier_mapping,
                )
                stats = manifest.get("statistics", {})
                if verbose:
                    print(f"  Samples: {stats.get('total_samples', 0)}")
                    print(f"  Glosses: {stats.get('unique_glosses', 0)}")

        except Exception as e:
            if verbose:
                print(f"  ERROR: {e}")
            results[dataset_name] = ConversionResult(
                dataset=dataset_name,
                source_format=dataset_config["source_format"],
                files_created=0,
                output_dir=output_dir,
                errors=[str(e)],
                duration_sec=time.time() - start_time,
            )

        if verbose:
            print()

    return results


def print_summary(results: Dict[str, ConversionResult]) -> None:
    """Print a summary of all conversions."""
    print("=" * 60)
    print("CONVERSION SUMMARY")
    print("=" * 60)

    total_files = 0
    total_errors = 0
    total_time = 0.0

    for dataset_name, result in sorted(results.items()):
        status = "OK" if not result.errors else "ERRORS"
        print(f"  {dataset_name:20} {result.files_created:6} files  [{status}]")
        total_files += result.files_created
        total_errors += len(result.errors)
        total_time += result.duration_sec

    print("-" * 60)
    print(f"  {'TOTAL':20} {total_files:6} files")
    print(f"  Errors: {total_errors}")
    print(f"  Time: {total_time:.2f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Convert all annotations to unified format"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Output directory (default: sltk/data/annotations/v1.0, git-ignored)"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        action="append",
        help="Specific dataset(s) to convert (can be repeated)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without converting"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Minimal output"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available datasets and exit"
    )

    args = parser.parse_args()

    # List mode
    if args.list:
        print("Available datasets (Phase 1):")
        config = get_config()
        for name, info in sorted(PHASE1_DATASETS.items()):
            dataset_info = config.get_dataset_info(name)
            status = "OK" if dataset_info and dataset_info["root"].exists() else "NOT FOUND"
            print(f"  {name:20} {info['source_format']:20} [{status}]")
        return 0

    # Determine output directory
    if args.output:
        output_root = args.output
    else:
        output_root = get_config().annotation_root

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # Run conversions
    verbose = not args.quiet
    results = convert_all(
        output_root=output_root,
        datasets=args.dataset,
        dry_run=args.dry_run,
        verbose=verbose,
    )

    # Print summary
    if results and not args.dry_run:
        print_summary(results)

    # Return error code if any failures
    if any(r.errors for r in results.values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
