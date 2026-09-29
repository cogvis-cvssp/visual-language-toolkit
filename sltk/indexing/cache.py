"""Cached, load-once accessor for index-detection backends.

:func:`get_index_detector` resolves a backend name through the registry,
resolves the weights folder for the requested language, loads the model
**once**, and caches the instance per ``(name, language, weights_dir, device,
threshold)`` -- so repeated calls reuse the loaded model. Thread-safe via
double-checked locking. Mirrors :mod:`sltk.segmentation.cache`.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from sltk.indexing.base import IndexDetectorConfig

_detectors: dict[tuple, object] = {}
_detector_lock = threading.Lock()


def _config_key(name: str, cfg: IndexDetectorConfig) -> tuple:
    weights_dir = str(cfg.weights_dir) if cfg.weights_dir is not None else None
    return (name, cfg.language, weights_dir, cfg.device, cfg.threshold)


def get_index_detector(
    name: str = "ipn",
    *,
    language: str = "bsl",
    weights_dir: str | None = None,
    device: str = "auto",
    threshold: float | None = None,
    config: IndexDetectorConfig | None = None,
):
    """Get or create a cached, loaded index detector.

    Args:
        name: A registered index-detection backend (see :func:`list_index_detectors`).
        language: ``"bsl"`` or ``"dgs"`` -- selects which released model to load.
            Ignored if ``config`` is given.
        weights_dir: Explicit local weights folder override. Ignored if
            ``config`` is given.
        device: Torch device string. Ignored if ``config`` is given.
        threshold: Index-probability decision threshold. Ignored if ``config``
            is given.
        config: Optional explicit config; when ``None`` one is built from the
            other keyword arguments.

    Returns:
        A loaded detector (e.g. :class:`~sltk.indexing.detector.IndexDetector`)
        ready for ``predict`` / ``predict_batch``.
    """
    from sltk.indexing.base import resolve_index_weights_dir
    from sltk.indexing.registry import get_index_detector_class

    det_cls, cfg_cls = get_index_detector_class(name)
    cfg = (
        config
        if config is not None
        else cfg_cls(language=language, weights_dir=weights_dir, device=device, threshold=threshold)
    )
    key = _config_key(name, cfg)

    inst = _detectors.get(key)
    if inst is not None:
        return inst
    with _detector_lock:
        inst = _detectors.get(key)
        if inst is not None:
            return inst
        weights_path = resolve_index_weights_dir(cfg.language, cfg.weights_dir)
        inst = det_cls.from_pretrained(  # type: ignore[attr-defined]
            weights_path, device=cfg.device, threshold=cfg.threshold
        )
        _detectors[key] = inst
        return inst


def reset_index_detectors() -> None:
    """Clear the index-detector cache (test helper)."""
    with _detector_lock:
        _detectors.clear()
