"""
Lightweight metric registry shared by the dispatch wrappers.

``translation_metrics`` (in :mod:`sltk.metrics.translation`) and
``production_metrics`` (in :mod:`sltk.metrics.production`) historically selected
metrics three different ways -- a sequential ``if``-chain and an inline ``dict``.
This module provides a single registry both consult so metric selection lives in
one place.

Registration is purely a thin index over the existing public metric functions:
it does NOT change their signatures, return types, or any numeric output. Each
metric function keeps being importable under its public name exactly as before.
The wrappers still own the order in which results are emitted (the translation
wrapper has a fixed canonical order, the production wrapper follows caller
order), so the registry only answers "is this name registered, and how do I call
its function for this kind?".
"""

from __future__ import annotations

from collections.abc import Callable

from sltk.exceptions import MetricsError

# Per-kind name -> callable maps. Kept as plain dicts so introspection helpers
# and the dispatch wrappers can read them directly.
TRANSLATION_METRICS: dict[str, Callable] = {}
PRODUCTION_METRICS: dict[str, Callable] = {}

_KIND_REGISTRIES: dict[str, dict[str, Callable]] = {
    "translation": TRANSLATION_METRICS,
    "production": PRODUCTION_METRICS,
}


# -----------------------------------------------------------------------------
# Scale metadata
# -----------------------------------------------------------------------------
# Foolproof, self-documenting scale information so callers never have to guess
# whether a number lives on 0-100 or 0-1, or whether higher or lower is better.
# This is metadata only -- it changes no numeric output.
#
#   scale:
#     "0-100"  -> percentage-style score (BLEU, chrF, TER)
#     "0-1"    -> fraction-style score (ROUGE, METEOR, BERTScore, WER, F1, IoU)
#     "0-inf"  -> unbounded error/distance (pose errors, BLEURT is roughly 0-1
#                 but learned and unclamped, so we treat it as a fraction below)
#   higher_is_better:
#     True  -> larger value = better (BLEU, ROUGE, F1, ...)
#     False -> smaller value = better (TER, WER, MPJPE, ...)
METRIC_INFO: dict[str, dict[str, object]] = {
    # --- translation: n-gram / surface metrics (0-100, higher better) ---
    "bleu1": {"scale": "0-100", "higher_is_better": True},
    "bleu2": {"scale": "0-100", "higher_is_better": True},
    "bleu3": {"scale": "0-100", "higher_is_better": True},
    "bleu4": {"scale": "0-100", "higher_is_better": True},
    "chrf": {"scale": "0-100", "higher_is_better": True},
    # TER is an edit rate on 0-100 where LOWER is better.
    "ter": {"scale": "0-100", "higher_is_better": False},
    # --- translation: fraction-style metrics (0-1) ---
    "rouge_l": {"scale": "0-1", "higher_is_better": True},
    "meteor": {"scale": "0-1", "higher_is_better": True},
    "bertscore": {"scale": "0-1", "higher_is_better": True},
    "bleurt": {"scale": "0-1", "higher_is_better": True},
    # WER is an error rate, >= 0, can exceed 1.0; LOWER is better.
    "wer": {"scale": "0-inf", "higher_is_better": False},
    # --- production: pose error metrics (unbounded, LOWER is better) ---
    "mpjpe": {"scale": "0-inf", "higher_is_better": False},
    "pa_mpjpe": {"scale": "0-inf", "higher_is_better": False},
    "dtw_mje": {"scale": "0-inf", "higher_is_better": False},
    "ape_mean": {"scale": "0-inf", "higher_is_better": False},
    # PCK is a fraction of correct keypoints (0-1), HIGHER is better.
    "pck": {"scale": "0-1", "higher_is_better": True},
    # --- segmentation: F1 / IoU style metrics (0-1, higher better) ---
    "boundary_precision": {"scale": "0-1", "higher_is_better": True},
    "boundary_recall": {"scale": "0-1", "higher_is_better": True},
    "boundary_f1": {"scale": "0-1", "higher_is_better": True},
    "mean_iou": {"scale": "0-1", "higher_is_better": True},
}


def get_metric_info(name: str) -> dict[str, object]:
    """Return scale metadata for metric ``name``.

    The returned mapping has keys ``"scale"`` (one of ``"0-100"``, ``"0-1"``,
    ``"0-inf"``) and ``"higher_is_better"`` (bool).

    Raises ``KeyError`` if no metadata is recorded for ``name``.
    """
    return METRIC_INFO[name]


def register_metric(name: str, kind: str) -> Callable[[Callable], Callable]:
    """Register a metric callable under ``name`` for the given ``kind``.

    ``kind`` must be ``'translation'`` or ``'production'``. The decorated object
    is returned unchanged, so decorating a function does not wrap or alter it.
    """
    try:
        registry = _KIND_REGISTRIES[kind]
    except KeyError:
        raise MetricsError(
            f"Unknown metric kind {kind!r}; expected one of {sorted(_KIND_REGISTRIES)}"
        ) from None

    def _decorator(func: Callable) -> Callable:
        registry[name] = func
        return func

    return _decorator


def get_metric(name: str, kind: str) -> Callable:
    """Return the registered callable for ``name`` of the given ``kind``.

    Raises ``KeyError`` if the metric is not registered for that kind.
    """
    try:
        registry = _KIND_REGISTRIES[kind]
    except KeyError:
        raise MetricsError(
            f"Unknown metric kind {kind!r}; expected one of {sorted(_KIND_REGISTRIES)}"
        ) from None
    return registry[name]


def list_metrics(kind: str | None = None) -> list[str] | dict[str, list[str]]:
    """List registered metric names.

    With ``kind`` given, returns the sorted list of names for that kind. With no
    ``kind``, returns a mapping of each kind to its sorted list of names.
    """
    if kind is None:
        return {k: sorted(reg) for k, reg in _KIND_REGISTRIES.items()}
    try:
        registry = _KIND_REGISTRIES[kind]
    except KeyError:
        raise MetricsError(
            f"Unknown metric kind {kind!r}; expected one of {sorted(_KIND_REGISTRIES)}"
        ) from None
    return sorted(registry)
