"""The ``nms`` command: detect non-manual signals from TEASER face data."""

from pathlib import Path

import click

from sltk.cli._helpers import _open_in_elan


@click.command("nms")
@click.argument("teaser_h5", type=click.Path(exists=True))
@click.option("--output", "-o", type=click.Path(), default=None, help="Output directory")
@click.option(
    "--format",
    "-f",
    "formats",
    type=click.Choice(["eaf", "json", "csv"]),
    multiple=True,
    default=["eaf"],
    help="Output formats (repeatable)",
)
@click.option("--video", type=click.Path(), default=None, help="Video path to link in ELAN output")
@click.option(
    "--nlf", type=click.Path(exists=True), default=None, help="NLF H5 file for gaze detection"
)
@click.option(
    "--detectors",
    type=str,
    default="all",
    help=(
        "Comma-separated detector names or 'all'. "
        "Valid names: all, blink, nod, shake, tilt, mouth, eyebrow, gaze, squint, lips"
    ),
)
@click.option("--no-adaptive", is_flag=True, default=False, help="Disable adaptive thresholds")
@click.option(
    "--open", "open_elan", is_flag=True, default=False, help="Open the output .eaf in ELAN"
)
def nms(teaser_h5, output, formats, video, nlf, detectors, no_adaptive, open_elan):
    """Detect non-manual signals from TEASER face data.

    Detects blinks, head nods/shakes/tilts, mouth movements,
    eyebrow raises, eye gaze, and squints.

    \b
    Examples:
      sltk nms video_teaser.h5
      sltk nms video_teaser.h5 --nlf video_nlf.h5 --video video.mp4
      sltk nms video_teaser.h5 --detectors blink,nod,shake -f json
    """
    from sltk.nms.constants import ALL_DETECTORS
    from sltk.nms.runner import detect_nms, export_results

    h5_path = Path(teaser_h5)
    out_dir = output if output else str(h5_path.parent)

    det_set = set(d.strip() for d in detectors.split(","))

    # Validate detector names up front so typos are reported rather than
    # silently dropped by detect_nms's intersection with ALL_DETECTORS.
    valid_detectors = ALL_DETECTORS | {"blink", "all"}
    unknown = det_set - valid_detectors
    if unknown:
        raise click.ClickException(
            f"Unknown detector name(s): {', '.join(sorted(unknown))}. "
            f"Valid names: {', '.join(sorted(valid_detectors))}"
        )

    click.echo(f"Detecting NMS in {h5_path.name}...")

    try:
        blinks, nms_events, quality = detect_nms(
            str(teaser_h5),
            detectors=det_set,
            no_adaptive=no_adaptive,
            smpl_path=nlf,
        )

        click.echo(f"  Tracking quality: {quality.detection_rate:.1%} detection rate")
        click.echo(f"  Blinks: {len(blinks)}")
        click.echo(f"  NMS events: {len(nms_events)}")

        # Count by tier
        from collections import Counter

        tier_counts = Counter(e.tier for e in nms_events)
        for tier, count in tier_counts.most_common():
            click.echo(f"    {tier:20s} {count:4d}")

        # Map format names
        fmt_map = {"eaf": "elan", "json": "json", "csv": "csv"}
        export_fmts = [fmt_map[f] for f in formats]

        paths = export_results(
            blinks,
            nms_events,
            str(teaser_h5),
            output_dir=out_dir,
            formats=export_fmts,
            media_path=video or "",
        )

        for fmt, path in paths.items():
            click.echo(f"  {fmt}: {path}")

        if open_elan and "elan" in paths:
            click.echo("\nOpening in ELAN...")
            _open_in_elan(paths["elan"])

    except FileNotFoundError as e:
        raise click.ClickException(str(e))
    except Exception as e:
        raise click.ClickException(f"NMS detection failed: {e}")
