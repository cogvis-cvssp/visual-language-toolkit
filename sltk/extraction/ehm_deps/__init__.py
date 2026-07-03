"""EHM (Expressive Human Mesh) body-model dependencies bundled with SLTK."""

from __future__ import annotations

import sys

# Register chumpy stub before any body-model pickle is loaded.
# MANO/FLAME/SMPL-X .pkl files were serialised with chumpy Ch arrays;
# chumpy itself is unmaintained and broken on Python 3.12+.
try:
    import chumpy  # noqa: F401
except (ImportError, AttributeError):
    from sltk.extraction.wilor_deps import chumpy_stub

    sys.modules.setdefault("chumpy", chumpy_stub)
    sys.modules.setdefault("chumpy.ch", chumpy_stub)

__all__ = ["EHM"]


def __getattr__(name: str) -> object:
    """Lazy-load to avoid heavy imports (torch, body models) at package init."""
    if name == "EHM":
        from sltk.extraction.ehm_deps.EHM import EHM

        return EHM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
