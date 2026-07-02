"""
Lazy registry for pose-extraction backends.

Mirrors the ``@register_converter`` / ``@register_format`` pattern (see
``docs/extending.md``) but stays **lazy**: registering a backend records only the
module path plus the extractor- and config-class *names* (strings).  The heavy
classes (and torch) are imported on demand inside :func:`get_extractor`, so
``import sltk`` and :func:`list_extractors` never pull torch.

Example:
    from sltk.extraction.registry import get_extractor, list_extractors

    list_extractors()                 # ["mediapipe", "nlf", ...] -- no torch
    Extractor, Config = get_extractor("wilor")   # imports torch on demand
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractorSpec:
    """Lazy descriptor for a registered extractor backend.

    Holds import coordinates as strings so registration does not import the
    extractor class (or torch).  Resolved on demand by :func:`get_extractor`.

    Attributes:
        module: Importable module path, e.g. ``"sltk.extraction.wilor"``.
        extractor_class: Name of the :class:`~sltk.extraction.base.PoseExtractor`
            subclass in that module, e.g. ``"WiLoRExtractor"``.
        config_class: Name of the config dataclass in that module, e.g.
            ``"WiLoRConfig"``.
    """

    module: str
    extractor_class: str
    config_class: str

    def resolve(self) -> tuple[type, type]:
        """Import the module and return ``(extractor_class, config_class)``.

        Uses :func:`importlib.import_module` + :func:`getattr` so the attributes
        are looked up *live* on the module — honouring any ``unittest.mock.patch``
        applied to ``<module>.<ClassName>``.

        Returns:
            A ``(ExtractorClass, ConfigClass)`` tuple.
        """
        mod = importlib.import_module(self.module)
        return getattr(mod, self.extractor_class), getattr(mod, self.config_class)


# Registry of extractor backends: name -> lazy descriptor.
EXTRACTORS: dict[str, ExtractorSpec] = {}


def register_extractor(name: str, *, module: str, extractor_class: str, config_class: str):
    """Register an extractor backend lazily.

    Records import coordinates as strings; nothing is imported until
    :func:`get_extractor` is called.  Intended to be invoked at module import
    time of this registry (it does **not** import the target module).

    Args:
        name: Canonical backend name (the value the CLI accepts as ``backend``).
        module: Importable module path holding the extractor and config classes.
        extractor_class: Name of the ``PoseExtractor`` subclass in ``module``.
        config_class: Name of the config dataclass in ``module``.

    Returns:
        The :class:`ExtractorSpec` that was registered.
    """
    spec = ExtractorSpec(
        module=module,
        extractor_class=extractor_class,
        config_class=config_class,
    )
    EXTRACTORS[name] = spec
    return spec


def get_extractor(name: str) -> tuple[type, type]:
    """Resolve a backend name to its ``(ExtractorClass, ConfigClass)``.

    This is where the heavy import (and torch) happens.

    Args:
        name: A registered backend name (see :func:`list_extractors`).

    Returns:
        The ``(ExtractorClass, ConfigClass)`` tuple for ``name``.

    Raises:
        KeyError: If ``name`` is not a registered backend.
    """
    try:
        spec = EXTRACTORS[name]
    except KeyError:
        available = ", ".join(sorted(EXTRACTORS))
        raise KeyError(f"Unknown extractor backend {name!r}. Available: {available}") from None
    return spec.resolve()


def list_extractors() -> list[str]:
    """List all registered backend names without importing them.

    Returns:
        Registered backend names (no torch import is triggered).
    """
    return list(EXTRACTORS.keys())


# =============================================================================
# Built-in backends
# =============================================================================
# Names match exactly what the CLI / ``extraction.__init__`` lazy map expose.

register_extractor(
    "mediapipe",
    module="sltk.extraction.mediapipe",
    extractor_class="MediaPipeExtractor",
    config_class="MediaPipeConfig",
)
register_extractor(
    "wilor",
    module="sltk.extraction.wilor",
    extractor_class="WiLoRExtractor",
    config_class="WiLoRConfig",
)
register_extractor(
    "nlf",
    module="sltk.extraction.nlf",
    extractor_class="NLFExtractor",
    config_class="NLFConfig",
)
register_extractor(
    "teaser",
    module="sltk.extraction.teaser",
    extractor_class="TeaserExtractor",
    config_class="TeaserConfig",
)
register_extractor(
    "ehm",
    module="sltk.extraction.ehm",
    extractor_class="EHMExtractor",
    config_class="EHMConfig",
)
# RTMPose is not supported at the moment — the wrapper (sltk/extraction/rtmpose.py)
# and its deps remain in-tree but it is not registered, so it is absent from
# list_extractors() / get_extractor() / the CLI. Re-add this call to re-enable.
