"""VLT CLI command modules.

Each module defines plain ``@click.command(...)`` functions (not attached to
the group); ``vlt.cli.main`` imports them and registers them with
``main.add_command(...)``.  Keeping the commands here, grouped by domain, lets
``main`` stay a thin wiring layer.
"""

from vlt.cli.commands.annotate import (
    annotation_formats,
    annotation_info,
    convert_annotations,
    from_elan,
    generate_manifest_cmd,
    to_elan,
    validate_annotations,
)
from vlt.cli.commands.evaluate import evaluate
from vlt.cli.commands.evaluate_production import evaluate_production
from vlt.cli.commands.extract import extract
from vlt.cli.commands.index import index
from vlt.cli.commands.inspect import convert, formats, info
from vlt.cli.commands.nms import nms
from vlt.cli.commands.pipeline import pipeline
from vlt.cli.commands.retrieve import retrieve
from vlt.cli.commands.segment import segment, spot
from vlt.cli.commands.smplfx import smplfx
from vlt.cli.commands.weights import download_weights

__all__ = [
    "annotation_formats",
    "annotation_info",
    "convert",
    "convert_annotations",
    "download_weights",
    "evaluate",
    "evaluate_production",
    "extract",
    "formats",
    "from_elan",
    "generate_manifest_cmd",
    "index",
    "info",
    "nms",
    "pipeline",
    "retrieve",
    "segment",
    "smplfx",
    "spot",
    "to_elan",
    "validate_annotations",
]
