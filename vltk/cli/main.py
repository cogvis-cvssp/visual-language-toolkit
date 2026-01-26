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


if __name__ == "__main__":
    main()
