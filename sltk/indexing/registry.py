"""Lazy registry for index-detection backends.

Mirrors :mod:`sltk.segmentation.registry` / :mod:`sltk.nms.registry`:
registering a backend records only the module path plus the detector- and
config-class *names* (strings). The heavy classes (and torch) are imported on
demand inside :func:`get_index_detector_class`, so ``import sltk`` and
:func:`list_index_detectors` never pull torch.

Example:
    from sltk.indexing.registry import get_index_detector_class, list_index_detectors

    list_index_detectors()                        # ["ipn"] -- no torch
    Detector, Config = get_index_detector_class("ipn")   # imports torch
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class IndexDetectorSpec:
    """Lazy descriptor for a registered index-detection backend.

    Attributes:
        module: Importable module path, e.g. ``"sltk.indexing.detector"``.
        detector_class: Name of the detector class in that module.
        config_class: Name of the config dataclass in that module.
    """

    module: str
    detector_class: str
    config_class: str

    def resolve(self) -> tuple[type, type]:
        """Import the module and return ``(DetectorClass, ConfigClass)``."""
        mod = importlib.import_module(self.module)
        return getattr(mod, self.detector_class), getattr(mod, self.config_class)


# Registry of index-detection backends: name -> lazy descriptor.
INDEX_DETECTORS: dict[str, IndexDetectorSpec] = {}


def register_index_detector(
    name: str, *, module: str, detector_class: str, config_class: str
) -> IndexDetectorSpec:
    """Register an index-detection backend lazily (records strings; imports nothing).

    Args:
        name: Canonical backend name (the value the CLI / :func:`get_index_detector` accept).
        module: Importable module path holding the detector and config classes.
        detector_class: Name of the detector class in ``module``.
        config_class: Name of the config dataclass in ``module``.

    Returns:
        The :class:`IndexDetectorSpec` that was registered.
    """
    spec = IndexDetectorSpec(
        module=module, detector_class=detector_class, config_class=config_class
    )
    INDEX_DETECTORS[name] = spec
    return spec


def get_index_detector_class(name: str) -> tuple[type, type]:
    """Resolve a backend name to its ``(DetectorClass, ConfigClass)``.

    This is where the heavy import (and torch) happens.

    Raises:
        KeyError: If ``name`` is not a registered backend.
    """
    try:
        spec = INDEX_DETECTORS[name]
    except KeyError:
        available = ", ".join(sorted(INDEX_DETECTORS))
        raise KeyError(f"Unknown index detector backend {name!r}. Available: {available}") from None
    return spec.resolve()


def list_index_detectors() -> list[str]:
    """List all registered index-detection backend names without importing them."""
    return list(INDEX_DETECTORS.keys())


# =============================================================================
# Built-in backends.
# =============================================================================

register_index_detector(
    "ipn",
    module="sltk.indexing.detector",
    detector_class="IndexDetector",
    config_class="IndexDetectorConfig",
)
