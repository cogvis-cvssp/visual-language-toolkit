"""
SLTK Command Line Interface.

Usage:

```text
sltk extract <backend> <video> [-o output.h5]
sltk segment <wilor.h5> [-o segments.json]
sltk spot <video> -s segments.json -D dict/
sltk nms <teaser.h5> [--nlf nlf.h5] [--video video.mp4]
sltk pipeline <video> [-o output_dir/]
sltk convert <input> <output> --from <format> --to <format>
sltk evaluate <predictions> <references> --task <task>
sltk to-elan <input> --output <output.eaf>
sltk from-elan <input.eaf> --output <output.json>
```

The individual commands live in :mod:`sltk.cli.commands`; this module just
defines the top-level ``@click.group()`` (with its logging callback) and wires
the commands onto it.  ``main`` is the console-script entry point referenced by
``[project.scripts]`` in ``pyproject.toml`` (``sltk = "sltk.cli.main:main"``).
"""

import logging

import click

from sltk.cli.commands import (
    annotation_formats,
    annotation_info,
    convert,
    convert_annotations,
    download_weights,
    evaluate,
    extract,
    formats,
    from_elan,
    generate_manifest_cmd,
    index,
    info,
    nms,
    pipeline,
    retrieve,
    segment,
    smplfx,
    spot,
    to_elan,
    validate_annotations,
)

logger = logging.getLogger(__name__)


@click.group()
@click.version_option(package_name="signlangtk")
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default="WARNING",
    show_default=True,
    help="Logging verbosity for the library's internal logger output.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase logging verbosity (-v=INFO, -vv=DEBUG). Overrides --log-level.",
)
@click.pass_context
def main(ctx, log_level, verbose):
    """Sign Language Toolkit - Tools for sign language research."""
    # Configure logging once for the whole CLI invocation.  Default is WARNING
    # so normal output is unchanged; -v/-vv (or --log-level) makes the library's
    # logger.* calls visible.
    if verbose >= 2:
        level = logging.DEBUG
    elif verbose == 1:
        level = logging.INFO
    else:
        level = getattr(logging, log_level.upper(), logging.WARNING)

    # ``import sltk`` installs a stream handler on the "sltk" logger (logs on
    # by default).  The CLI configures the root logger instead so *all*
    # libraries are visible, so drop the SLTK-specific handler first — otherwise
    # SLTK records would print twice (once per handler via propagation).
    from sltk.logging_utils import remove_logging

    remove_logging()

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Honour the resolved level even if logging was already configured earlier
    # in the process (basicConfig is a no-op when handlers already exist).
    logging.getLogger().setLevel(level)

    ctx.ensure_object(dict)
    ctx.obj["log_level"] = level


# Register every command on the group.  add_command uses each command's own
# name (set in the command modules), so the CLI invocation strings are
# unchanged from when these were defined with @main.command(...).
main.add_command(convert)
main.add_command(evaluate)
main.add_command(to_elan)
main.add_command(from_elan)
main.add_command(info)
main.add_command(formats)
main.add_command(convert_annotations)
main.add_command(validate_annotations)
main.add_command(generate_manifest_cmd)
main.add_command(annotation_formats)
main.add_command(annotation_info)
main.add_command(extract)
main.add_command(index)
main.add_command(segment)
main.add_command(spot)
main.add_command(nms)
main.add_command(smplfx)
main.add_command(pipeline)
main.add_command(download_weights)
main.add_command(retrieve)


if __name__ == "__main__":
    main()
