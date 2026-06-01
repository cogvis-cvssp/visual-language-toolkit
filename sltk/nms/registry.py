"""Lazy registry for NMS detection *backends*.

Mirrors :mod:`sltk.extraction.registry`. This selects which detector *model /
pipeline* to instantiate (today only ``"teaser"``); it is distinct from the
per-*signal* detector registry in :mod:`sltk.nms.detectors.registry` (blink, nod,
mouth, …), which is a sub-component the ``teaser`` backend uses internally.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class NMSSpec:
    """Lazy descriptor for a registered NMS backend."""

    module: str
    detector_class: str
    config_class: str

    def resolve(self) -> tuple[type, type]:
        mod = importlib.import_module(self.module)
        return getattr(mod, self.detector_class), getattr(mod, self.config_class)


NMS_BACKENDS: dict[str, NMSSpec] = {}


def register_nms_detector(name: str, *, module: str, detector_class: str, config_class: str):
    """Register an NMS backend lazily (records strings; imports nothing)."""
    spec = NMSSpec(module=module, detector_class=detector_class, config_class=config_class)
    NMS_BACKENDS[name] = spec
    return spec


def get_nms_detector_class(name: str) -> tuple[type, type]:
    """Resolve a backend name to its ``(DetectorClass, ConfigClass)``.

    Raises:
        KeyError: If ``name`` is not a registered backend.
    """
    try:
        spec = NMS_BACKENDS[name]
    except KeyError:
        available = ", ".join(sorted(NMS_BACKENDS))
        raise KeyError(f"Unknown NMS backend {name!r}. Available: {available}") from None
    return spec.resolve()


def list_nms_detectors() -> list[str]:
    """List all registered NMS backend names without importing them."""
    return list(NMS_BACKENDS.keys())


register_nms_detector(
    "teaser",
    module="sltk.nms.teaser_detector",
    detector_class="NonManualSignalDetector",
    config_class="TeaserNMSConfig",
)
