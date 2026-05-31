"""Inspection / format utility commands: ``convert``, ``info``, ``formats``."""

from pathlib import Path

import click


@click.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.argument("output_path", type=click.Path())
@click.option("--from", "from_format", required=True, help="Source pose format")
@click.option("--to", "to_format", required=True, help="Target pose format")
@click.option("--fps", type=float, default=25.0, help="Frames per second")
def convert(input_path, output_path, from_format, to_format, fps):
    """Convert poses between formats."""
    from sltk.data.core import PoseSequence

    try:
        click.echo(f"Loading {input_path} as {from_format}...")
        poses = PoseSequence.load(input_path, format=from_format, fps=fps)
        click.echo(f"  Loaded {poses.num_frames} frames")

        if from_format != to_format:
            click.echo(f"Converting to {to_format}...")
            poses = poses.to_format(to_format)

        click.echo(f"Saving to {output_path}...")
        poses.save(output_path)

        click.echo("Done!")
    except FileNotFoundError:
        raise click.ClickException(f"Input file not found: {input_path}")
    except ValueError as e:
        raise click.ClickException(f"Invalid pose format or data: {e}")
    except PermissionError as e:
        raise click.ClickException(f"Permission denied: {e}")
    except Exception as e:
        raise click.ClickException(f"Conversion failed: {e}")


@click.command("info")
@click.argument("path", type=click.Path(exists=True))
def info(path):
    """Show information about a file (H5, ELAN, etc.)."""
    path = Path(path)

    if not path.exists():
        raise click.ClickException(f"File not found: {path}")

    suffix = path.suffix.lower()

    try:
        if suffix == ".h5":
            from sltk.io.h5 import get_h5_metadata

            try:
                meta = get_h5_metadata(path)
            except PermissionError:
                raise click.ClickException(f"Permission denied reading: {path}")
            except Exception as e:
                raise click.ClickException(f"Failed to read H5 file: {e}")

            click.echo(f"H5 File: {path.name}")
            click.echo(f"  Format: {meta.get('format', 'unknown')}")
            click.echo(f"  Frames: {meta.get('num_frames', 'unknown')}")
            click.echo(f"  Features: {', '.join(meta.get('features', [])[:5])}")
            if len(meta.get("features", [])) > 5:
                click.echo(f"    ... and {len(meta['features']) - 5} more")

        elif suffix == ".eaf":
            from sltk.io.elan import get_eaf_metadata, read_eaf

            try:
                meta = get_eaf_metadata(path)
                segments = read_eaf(path)
            except PermissionError:
                raise click.ClickException(f"Permission denied reading: {path}")
            except Exception as e:
                error_msg = str(e)
                if "xml" in error_msg.lower() or "parse" in error_msg.lower():
                    raise click.ClickException(
                        f"Failed to parse ELAN file (possibly corrupt or invalid XML): {e}"
                    )
                raise click.ClickException(f"Failed to read ELAN file: {e}")

            click.echo(f"ELAN File: {path.name}")
            click.echo(f"  Author: {meta.get('author', 'unknown')}")
            click.echo(f"  Tiers: {', '.join(meta.get('tiers', []))}")
            click.echo(f"  Total segments: {len(segments)}")
            for tier_name in meta.get("tiers", []):
                tier_segs = segments.filter_by_tier(tier_name)
                click.echo(f"    {tier_name}: {len(tier_segs)} segments")

        else:
            raise click.ClickException(
                f"Unsupported file type: {suffix}. Supported types: .h5, .eaf"
            )

    except click.ClickException:
        raise
    except Exception as e:
        raise click.ClickException(f"Failed to read file info: {e}")


@click.command("formats")
def formats():
    """List supported pose formats."""
    from sltk.data.formats import list_formats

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
