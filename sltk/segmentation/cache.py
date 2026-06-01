"""Cached, load-once accessor for segmenter backends.

Replaces the former ``get_runner`` singleton. :func:`get_segmenter` resolves a
backend name through the registry, builds its config (so ``__post_init__``
resolves device + checkpoint), loads the heavy model **once**, and caches the
instance per ``(name, checkpoint, device)`` — so repeated calls reuse the loaded
model. Thread-safe via double-checked locking.
"""

from __future__ import annotations

import threading
from dataclasses import fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sltk.segmentation.base import BaseSegmenter, SegmenterConfig

_segmenters: dict[tuple, BaseSegmenter] = {}
_segmenter_lock = threading.Lock()


def _config_key(name: str, cfg) -> tuple:
    """Build a hashable cache key from *all* of the config's fields.

    Mirrors :func:`sltk.nms.cache._config_key`. Keying on every field (not just
    checkpoint/device) prevents silently reusing a model loaded with a different
    ``window_size`` (or any other config knob) for the same checkpoint.
    """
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


def get_segmenter(
    name: str = "transformer",
    *,
    config: SegmenterConfig | None = None,
) -> BaseSegmenter:
    """Get or create a cached, loaded segmenter for ``(name, checkpoint, device)``.

    Args:
        name: A registered segmenter backend (see ``list_segmenters()``).
        config: Optional explicit config; when ``None`` the backend's default
            config is used (resolving device + bundled checkpoint).

    Returns:
        A loaded :class:`~sltk.segmentation.base.BaseSegmenter` ready for ``predict``.
    """
    from sltk.segmentation.registry import get_segmenter_class

    seg_cls, cfg_cls = get_segmenter_class(name)
    cfg = config if config is not None else cfg_cls()
    key = _config_key(name, cfg)

    inst = _segmenters.get(key)
    if inst is not None:
        return inst
    with _segmenter_lock:
        inst = _segmenters.get(key)
        if inst is not None:
            return inst
        inst = seg_cls(cfg)
        inst.load_model()
        _segmenters[key] = inst
        return inst


def reset_segmenters() -> None:
    """Clear the segmenter cache (test helper)."""
    with _segmenter_lock:
        _segmenters.clear()
