"""SLTK CLI command modules.

Each module defines plain ``@click.command(...)`` functions (not attached to
the group); ``sltk.cli.main`` imports them and registers them with
``main.add_command(...)``.  Keeping the commands here, grouped by domain, lets
``main`` stay a thin wiring layer.
"""

from sltk.cli.commands.annotate import (
    annotation_formats,
    annotation_info,
    convert_annotations,
    from_elan,
    generate_manifest_cmd,
    to_elan,
    validate_annotations,
)
from sltk.cli.commands.evaluate import evaluate
from sltk.cli.commands.extract import extract
from sltk.cli.commands.index import index
from sltk.cli.commands.inspect import convert, formats, info
from sltk.cli.commands.nms import nms
from sltk.cli.commands.pipeline import pipeline
from sltk.cli.commands.retrieve import retrieve
from sltk.cli.commands.segment import segment, spot
from sltk.cli.commands.smplfx import smplfx
from sltk.cli.commands.weights import download_weights

__all__ = [
    "annotation_formats",
    "annotation_info",
    "convert",
    "convert_annotations",
    "download_weights",
    "evaluate",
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
