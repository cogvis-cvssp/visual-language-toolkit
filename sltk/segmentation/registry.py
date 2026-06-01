"""Lazy registry for sign-segmentation backends.

Mirrors :mod:`sltk.extraction.registry`: registering a backend records only the
module path plus the segmenter- and config-class *names* (strings). The heavy
classes (and torch) are imported on demand inside :func:`get_segmenter_class`, so
``import sltk`` and :func:`list_segmenters` never pull torch.

Example:
    from sltk.segmentation.registry import get_segmenter_class, list_segmenters

    list_segmenters()                       # ["transformer", ...] -- no torch
    Segmenter, Config = get_segmenter_class("transformer")   # imports torch
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SegmenterSpec:
    """Lazy descriptor for a registered segmenter backend.

    Attributes:
        module: Importable module path, e.g. ``"sltk.segmentation.transformer_segmenter"``.
        segmenter_class: Name of the :class:`~sltk.segmentation.base.BaseSegmenter`
            subclass in that module.
        config_class: Name of the config dataclass in that module.
    """

    module: str
    segmenter_class: str
    config_class: str

    def resolve(self) -> tuple[type, type]:
        """Import the module and return ``(SegmenterClass, ConfigClass)``.

        Uses ``importlib.import_module`` + ``getattr`` so attributes are looked up
        *live* on the module (honouring any ``unittest.mock.patch``).
        """
        mod = importlib.import_module(self.module)
        return getattr(mod, self.segmenter_class), getattr(mod, self.config_class)


# Registry of segmenter backends: name -> lazy descriptor.
SEGMENTERS: dict[str, SegmenterSpec] = {}


def register_segmenter(
    name: str, *, module: str, segmenter_class: str, config_class: str
) -> SegmenterSpec:
    """Register a segmenter backend lazily (records strings; imports nothing).

    Args:
        name: Canonical backend name (the value the CLI / :func:`get_segmenter` accept).
        module: Importable module path holding the segmenter and config classes.
        segmenter_class: Name of the ``BaseSegmenter`` subclass in ``module``.
        config_class: Name of the config dataclass in ``module``.

    Returns:
        The :class:`SegmenterSpec` that was registered.
    """
    spec = SegmenterSpec(
        module=module,
        segmenter_class=segmenter_class,
        config_class=config_class,
    )
    SEGMENTERS[name] = spec
    return spec


def get_segmenter_class(name: str) -> tuple[type, type]:
    """Resolve a backend name to its ``(SegmenterClass, ConfigClass)``.

    This is where the heavy import (and torch) happens.

    Raises:
        KeyError: If ``name`` is not a registered backend.
    """
    try:
        spec = SEGMENTERS[name]
    except KeyError:
        available = ", ".join(sorted(SEGMENTERS))
        raise KeyError(f"Unknown segmenter backend {name!r}. Available: {available}") from None
    return spec.resolve()


def list_segmenters() -> list[str]:
    """List all registered segmenter backend names without importing them."""
    return list(SEGMENTERS.keys())


# =============================================================================
# Built-in backends (names match what the CLI / __init__ lazy map expose).
# =============================================================================

register_segmenter(
    "transformer",
    module="sltk.segmentation.transformer_segmenter",
    segmenter_class="TransformerSegmenter",
    config_class="TransformerSegmenterConfig",
)
