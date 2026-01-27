"""
VLTK Command Line Interface.

Usage:
    vltk convert <input> <output> --from <format> --to <format>
    vltk evaluate <predictions> <references> --task <task>
    vltk to-elan <input> --output <output.eaf>
    vltk from-elan <input.eaf> --output <output.json>
"""

import json
from pathlib import Path

import click


@click.group()
@click.version_option(package_name="vltk")
def main():
    """Visual Language Toolkit - Tools for sign language research."""
    pass


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--from", "from_format", required=True, help="Source pose format")
@click.option("--to", "to_format", required=True, help="Target pose format")
@click.option("--fps", type=float, default=25.0, help="Frames per second")
def convert(input_path, output_path, from_format, to_format, fps):
    """Convert poses between formats."""
    from vltk.data.core import PoseSequence

    click.echo(f"Loading {input_path} as {from_format}...")
    poses = PoseSequence.load(input_path, format=from_format, fps=fps)
    click.echo(f"  Loaded {poses.num_frames} frames")

    if from_format != to_format:
        click.echo(f"Converting to {to_format}...")
        poses = poses.to_format(to_format)

    click.echo(f"Saving to {output_path}...")
    poses.save(output_path)

    click.echo("Done!")


@main.command()
@click.argument("predictions", type=click.Path(exists=True))
@click.argument("references", type=click.Path(exists=True))
@click.option(
    "--task",
    type=click.Choice(["translation", "segmentation"]),
    required=True,
    help="Evaluation task",
)
@click.option("--output", "-o", type=click.Path(), help="Output JSON file")
@click.option("--tolerance", type=float, default=0.1, help="Boundary tolerance (segmentation)")
def evaluate(predictions, references, task, output, tolerance):
    """Evaluate predictions against references."""
    if task == "translation":
        from vltk.metrics.translation import translation_metrics

        with open(predictions) as f:
            preds = [line.strip() for line in f if line.strip()]
        with open(references) as f:
            refs = [line.strip() for line in f if line.strip()]

        if len(preds) != len(refs):
            raise click.ClickException(
                f"Length mismatch: {len(preds)} predictions vs {len(refs)} references"
            )

        results = translation_metrics(preds, refs)

    elif task == "segmentation":
        from vltk.metrics.segmentation import segmentation_metrics
        from vltk.io.elan import read_eaf

        preds = read_eaf(predictions)
        refs = read_eaf(references)

        results = segmentation_metrics(preds, refs, tolerance_sec=tolerance)

    # Display results
    click.echo("\nResults:")
    for metric, value in sorted(results.items()):
        click.echo(f"  {metric}: {value:.4f}")

    # Save if requested
    if output:
        with open(output, "w") as f:
            json.dump(results, f, indent=2)
        click.echo(f"\nSaved to {output}")


@main.command("to-elan")
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), required=True, help="Output .eaf file")
@click.option("--video", type=click.Path(), help="Source video to link")
@click.option("--tier", default="default", help="ELAN tier name")
def to_elan(input_path, output, video, tier):
    """Export segments to ELAN format.

    Input should be a JSON file with segments:
    [{"start": 0.0, "end": 1.5, "label": "HELLO"}, ...]
    """
    from vltk.data.core import Segment, SegmentList

    with open(input_path) as f:
        data = json.load(f)

    segments = SegmentList(
        [
            Segment(
                start=s["start"],
                end=s["end"],
                label=s.get("label"),
                tier=s.get("tier", tier),
                confidence=s.get("confidence"),
            )
            for s in data
        ]
    )

    segments.to_elan(output, video_path=video)
    click.echo(f"Exported {len(segments)} segments to {output}")


@main.command("from-elan")
@click.argument("eaf_path", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), help="Output JSON file")
@click.option("--tier", multiple=True, help="Tiers to extract (default: all)")
def from_elan(eaf_path, output, tier):
    """Import segments from ELAN format."""
    from vltk.io.elan import read_eaf

    tiers = list(tier) if tier else None
    segments = read_eaf(eaf_path, tiers=tiers)

    click.echo(f"Loaded {len(segments)} segments from {len(segments.tiers)} tiers:")
    for tier_name in segments.tiers:
        tier_segs = segments.filter_by_tier(tier_name)
        click.echo(f"  {tier_name}: {len(tier_segs)} segments")

    if output:
        data = [
            {
                "start": s.start,
                "end": s.end,
                "duration": s.duration,
                "label": s.label,
                "tier": s.tier,
                "confidence": s.confidence,
            }
            for s in segments
        ]
        with open(output, "w") as f:
            json.dump(data, f, indent=2)
        click.echo(f"\nSaved to {output}")


@main.command("info")
@click.argument("path", type=click.Path(exists=True))
def info(path):
    """Show information about a file (H5, ELAN, etc.)."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".h5":
        from vltk.io.h5 import get_h5_metadata

        meta = get_h5_metadata(path)
        click.echo(f"H5 File: {path.name}")
        click.echo(f"  Format: {meta.get('format', 'unknown')}")
        click.echo(f"  Frames: {meta.get('num_frames', 'unknown')}")
        click.echo(f"  Features: {', '.join(meta.get('features', [])[:5])}")
        if len(meta.get("features", [])) > 5:
            click.echo(f"    ... and {len(meta['features']) - 5} more")

    elif suffix == ".eaf":
        from vltk.io.elan import get_eaf_metadata, read_eaf

        meta = get_eaf_metadata(path)
        segments = read_eaf(path)

        click.echo(f"ELAN File: {path.name}")
        click.echo(f"  Author: {meta.get('author', 'unknown')}")
        click.echo(f"  Tiers: {', '.join(meta.get('tiers', []))}")
        click.echo(f"  Total segments: {len(segments)}")
        for tier_name in meta.get("tiers", []):
            tier_segs = segments.filter_by_tier(tier_name)
            click.echo(f"    {tier_name}: {len(tier_segs)} segments")

    else:
        click.echo(f"Unknown file type: {suffix}")


@main.command("formats")
def formats():
    """List supported pose formats."""
    from vltk.data.formats import list_formats

    fmts = list_formats()
    click.echo("Supported pose formats:\n")

    for name, info in sorted(fmts.items()):
        status = []
        if info.get("can_load"):
            status.append("load")
        if info.get("can_save"):
            status.append("save")

        desc = info.get("description", "")
        click.echo(f"  {name}")
        if desc:
            click.echo(f"    {desc}")
        click.echo(f"    Capabilities: {', '.join(status)}")
        click.echo()


# =============================================================================
# Annotation Conversion Commands
# =============================================================================

@main.command("convert-annotations")
@click.argument("dataset", type=str)
@click.option("--source", "-s", type=click.Path(exists=True), required=True,
              help="Source directory with raw annotations")
@click.option("--output", "-o", type=click.Path(), required=True,
              help="Output directory for unified annotations")
@click.option("--format", "-f", "source_format", type=str, default=None,
              help="Source format (auto-detected if not specified)")
@click.option("--generate-manifest/--no-manifest", default=True,
              help="Generate manifest.json after conversion")
def convert_annotations(dataset, source, output, source_format, generate_manifest):
    """Convert raw annotations to unified format.

    Supported formats: elan, wlasl_json, msasl_json, asldict_json,
    how2sign_csv, asl_citizen_csv, bobsl, csl_daily_json, vtt, phoenix_csv, ytsl_tsv
    """
    from vltk.io.converters import convert_dataset, list_converters
    from vltk.io.annotations import generate_manifest as gen_manifest

    click.echo(f"Converting {dataset} annotations...")
    click.echo(f"  Source: {source}")
    click.echo(f"  Output: {output}")

    if source_format:
        click.echo(f"  Format: {source_format}")
    else:
        click.echo("  Format: auto-detect")

    # Run conversion
    result = convert_dataset(
        dataset=dataset,
        source_dir=source,
        output_dir=output,
        source_format=source_format,
    )

    click.echo(f"\nConversion complete:")
    click.echo(f"  Files created: {result.files_created}")
    click.echo(f"  Duration: {result.duration_sec:.2f}s")

    if result.errors:
        click.echo(f"  Errors: {len(result.errors)}")
        for err in result.errors[:5]:
            click.echo(f"    - {err}")
        if len(result.errors) > 5:
            click.echo(f"    ... and {len(result.errors) - 5} more")

    # Generate manifest
    if generate_manifest and result.files_created > 0:
        click.echo("\nGenerating manifest...")
        manifest = gen_manifest(
            annotation_dir=output,
            dataset=dataset,
            source_format=result.source_format,
        )
        stats = manifest.get("statistics", {})
        click.echo(f"  Total samples: {stats.get('total_samples', 0)}")
        click.echo(f"  Total segments: {stats.get('total_segments', 0)}")
        click.echo(f"  Unique glosses: {stats.get('unique_glosses', 0)}")


@main.command("validate-annotations")
@click.argument("path", type=click.Path(exists=True))
@click.option("--strict/--no-strict", default=False,
              help="Use strict JSON schema validation (requires jsonschema)")
def validate_annotations(path, strict):
    """Validate unified annotation files.

    PATH can be a single JSON file or a directory of annotations.
    """
    from vltk.io.annotations import validate_annotation

    path = Path(path)
    files_to_check = []

    if path.is_file():
        files_to_check = [path]
    else:
        files_to_check = list(path.glob("*.json"))
        # Exclude manifest
        files_to_check = [f for f in files_to_check if f.name != "manifest.json"]

    click.echo(f"Validating {len(files_to_check)} files...")

    valid_count = 0
    invalid_count = 0
    all_errors = []

    for file_path in files_to_check:
        is_valid, errors = validate_annotation(file_path, strict=strict)

        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1
            all_errors.append((file_path.name, errors))

    click.echo(f"\nResults:")
    click.echo(f"  Valid: {valid_count}")
    click.echo(f"  Invalid: {invalid_count}")

    if all_errors:
        click.echo(f"\nErrors:")
        for filename, errors in all_errors[:10]:
            click.echo(f"  {filename}:")
            for err in errors[:3]:
                click.echo(f"    - {err}")
            if len(errors) > 3:
                click.echo(f"    ... and {len(errors) - 3} more")

        if len(all_errors) > 10:
            click.echo(f"\n  ... and {len(all_errors) - 10} more files with errors")


@main.command("generate-manifest")
@click.argument("annotation_dir", type=click.Path(exists=True))
@click.option("--dataset", "-d", type=str, required=True, help="Dataset name")
@click.option("--format", "-f", "source_format", type=str, default=None,
              help="Original annotation format")
def generate_manifest_cmd(annotation_dir, dataset, source_format):
    """Generate a manifest.json for a unified annotation directory."""
    from vltk.io.annotations import generate_manifest

    click.echo(f"Generating manifest for {dataset}...")

    manifest = generate_manifest(
        annotation_dir=annotation_dir,
        dataset=dataset,
        source_format=source_format,
    )

    stats = manifest.get("statistics", {})
    click.echo(f"\nManifest generated:")
    click.echo(f"  Total samples: {stats.get('total_samples', 0)}")
    click.echo(f"  Total segments: {stats.get('total_segments', 0)}")
    click.echo(f"  Unique glosses: {stats.get('unique_glosses', 0)}")
    click.echo(f"  Unique signers: {stats.get('unique_signers', 0)}")
    click.echo(f"  Total duration: {stats.get('total_duration_sec', 0):.1f}s")

    if stats.get("samples_by_split"):
        click.echo(f"  Splits:")
        for split, count in stats["samples_by_split"].items():
            click.echo(f"    {split}: {count}")

    click.echo(f"\nSaved to {annotation_dir}/manifest.json")


@main.command("annotation-formats")
def annotation_formats():
    """List supported annotation formats for conversion."""
    from vltk.io.converters import list_converters

    converters = list_converters()
    click.echo("Supported annotation formats:\n")

    format_info = {
        "elan": "ELAN .eaf files (BSLCP, BSLCP2)",
        "wlasl_json": "WLASL JSON format (nested gloss/instances)",
        "msasl_json": "MS-ASL JSON format (flat array)",
        "asldict_json": "ASLDict/BSLDict JSON (word entries)",
        "how2sign_csv": "How2Sign CSV (VIDEO_ID, SENTENCE, etc.)",
        "asl_citizen_csv": "ASL Citizen CSV format",
        "phoenix_csv": "Phoenix-2014 CSV (pipe-delimited)",
        "bobsl": "BOBSL TSV + VTT subtitles",
        "csl_daily_json": "CSL-Daily JSON format",
        "vtt": "WebVTT/SRT subtitle files",
        "bslzone": "BSLZone VTT + scene lists",
        "ytsl_tsv": "YTSL-25 TSV format",
    }

    for name in sorted(converters):
        desc = format_info.get(name, "")
        click.echo(f"  {name}")
        if desc:
            click.echo(f"    {desc}")
        click.echo()


@main.command("annotation-info")
@click.argument("path", type=click.Path(exists=True))
def annotation_info(path):
    """Show information about a unified annotation file or directory."""
    from vltk.io.annotations import read_unified_annotation, read_manifest

    path = Path(path)

    if path.is_file():
        if path.name == "manifest.json":
            # Show manifest info
            manifest = read_manifest(path)
            click.echo(f"Manifest: {path.parent.name}")
            click.echo(f"  Dataset: {manifest.get('dataset')}")
            click.echo(f"  Version: {manifest.get('version')}")
            click.echo(f"  Source format: {manifest.get('source_format', 'unknown')}")

            stats = manifest.get("statistics", {})
            click.echo(f"\nStatistics:")
            click.echo(f"  Total samples: {stats.get('total_samples', 0)}")
            click.echo(f"  Total segments: {stats.get('total_segments', 0)}")
            click.echo(f"  Unique glosses: {stats.get('unique_glosses', 0)}")
            click.echo(f"  Unique signers: {stats.get('unique_signers', 0)}")

            if stats.get("samples_by_split"):
                click.echo(f"\n  Samples by split:")
                for split, count in stats["samples_by_split"].items():
                    click.echo(f"    {split}: {count}")
        else:
            # Show single annotation info
            sample = read_unified_annotation(path)
            click.echo(f"Sample: {sample.id}")
            click.echo(f"  Dataset: {sample.dataset}")
            click.echo(f"  Split: {sample.split or 'unknown'}")

            if sample.segments:
                click.echo(f"  Segments: {len(sample.segments)}")
                for tier in sample.segments.tiers:
                    tier_segs = sample.segments.filter_by_tier(tier)
                    click.echo(f"    {tier}: {len(tier_segs)}")

            if sample.glosses:
                click.echo(f"  Glosses: {len(sample.glosses)}")
                if len(sample.glosses) <= 10:
                    click.echo(f"    {' '.join(sample.glosses)}")

            if sample.text:
                text_preview = sample.text[:100] + "..." if len(sample.text) > 100 else sample.text
                click.echo(f"  Text: {text_preview}")

    else:
        # Directory - show summary
        manifest_path = path / "manifest.json"
        if manifest_path.exists():
            manifest = read_manifest(manifest_path)
            stats = manifest.get("statistics", {})
            click.echo(f"Dataset: {manifest.get('dataset')}")
            click.echo(f"  Samples: {stats.get('total_samples', 0)}")
            click.echo(f"  Segments: {stats.get('total_segments', 0)}")
            click.echo(f"  Glosses: {stats.get('unique_glosses', 0)}")
        else:
            # Count files
            json_files = list(path.glob("*.json"))
            click.echo(f"Directory: {path.name}")
            click.echo(f"  JSON files: {len(json_files)}")
            click.echo("  (No manifest.json found - run 'vltk generate-manifest')")


if __name__ == "__main__":
    main()
