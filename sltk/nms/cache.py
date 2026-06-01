"""Cached accessor for NMS detector backends.

:func:`get_nms_detector` resolves a backend name through the registry, builds its
config, and caches the instance per ``(name, config-identity)``. NMS detectors
hold no heavy model, but the cached factory keeps the API symmetric with
``get_segmenter`` / ``get_extractor`` and avoids re-validating config on repeated
calls. Thread-safe via double-checked locking.
"""

from __future__ import annotations

import threading
from dataclasses import fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sltk.nms.base import BaseNMSDetector, NMSConfig

_detectors: dict[tuple, BaseNMSDetector] = {}
_detector_lock = threading.Lock()


def _config_key(name: str, cfg) -> tuple:
    """Build a hashable cache key from the config's scalar fields."""
    parts: list = [name]
    for f in fields(cfg):
        v = getattr(cfg, f.name)
        if isinstance(v, dict):
            v = tuple(sorted(v.items()))
        elif isinstance(v, (set, frozenset)):
            v = tuple(sorted(v))
        elif isinstance(v, list):
            v = tuple(v)
        parts.append((f.name, v))
    return tuple(parts)


def get_nms_detector(
    name: str = "teaser",
    *,
    config: NMSConfig | None = None,
) -> BaseNMSDetector:
    """Get or create a cached NMS detector for ``(name, config)``.

    Args:
        name: A registered NMS backend (see ``list_nms_detectors()``).
        config: Optional explicit config; ``None`` uses the backend default.

    Returns:
        A :class:`~sltk.nms.base.BaseNMSDetector` ready for ``detect`` / ``export``.
    """
    from sltk.nms.registry import get_nms_detector_class

    det_cls, cfg_cls = get_nms_detector_class(name)
    cfg = config if config is not None else cfg_cls()
    key = _config_key(name, cfg)

    inst = _detectors.get(key)
    if inst is not None:
        return inst
    with _detector_lock:
        inst = _detectors.get(key)
        if inst is not None:
            return inst
        inst = det_cls(cfg)
        _detectors[key] = inst
        return inst


def reset_nms_detectors() -> None:
    """Clear the detector cache (test helper)."""
    with _detector_lock:
        _detectors.clear()
