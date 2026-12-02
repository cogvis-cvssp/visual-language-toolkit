"""Lazy registries for embedder and spotter backends.

Mirrors :mod:`vlt.extraction.registry` with two parallel registries:

* **Embedders** — ``register_embedder`` / ``get_embedder_class`` / ``list_embedders``.
* **Spotters** — ``register_spotter`` / ``get_spotter_class`` / ``list_spotters``.

Registration records only strings, so ``import vlt`` and ``list_*`` never pull
torch/cv2. The cached ``get_embedder`` / ``get_spotter`` accessors load the heavy
model once and reuse it (replacing the former ``get_pipeline`` singleton).
"""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from vlt.embedding.base import BasePoseEmbedder, BaseSpotter, BaseVideoEmbedder


# ---------------------------------------------------------------------------
# Embedder registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbedderSpec:
    module: str
    embedder_class: str
    config_class: str
    pose: bool = False  # embeds pose clips (a BasePoseEmbedder), not video

    def resolve(self) -> tuple[type, type]:
        mod = importlib.import_module(self.module)
        return getattr(mod, self.embedder_class), getattr(mod, self.config_class)


EMBEDDERS: dict[str, EmbedderSpec] = {}


def register_embedder(
    name: str, *, module: str, embedder_class: str, config_class: str, pose: bool = False
):
    """Register an embedder backend lazily (records strings; imports nothing).

    ``pose=True`` marks a pose-clip embedder (a ``BasePoseEmbedder``), so ``get_spotter``
    can reject it without importing the backend (and torch).
    """
    spec = EmbedderSpec(
        module=module, embedder_class=embedder_class, config_class=config_class, pose=pose
    )
    EMBEDDERS[name] = spec
    return spec


def _embedder_spec(name: str) -> EmbedderSpec:
    try:
        return EMBEDDERS[name]
    except KeyError:
        available = ", ".join(sorted(EMBEDDERS))
        raise KeyError(f"Unknown embedder backend {name!r}. Available: {available}") from None


def get_embedder_class(name: str) -> tuple[type, type]:
    """Resolve a name to ``(EmbedderClass, ConfigClass)`` (imports torch)."""
    return _embedder_spec(name).resolve()


def list_embedders() -> list[str]:
    """List registered embedder names without importing them."""
    return list(EMBEDDERS.keys())


# ---------------------------------------------------------------------------
# Spotter registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpotterSpec:
    module: str
    spotter_class: str

    def resolve(self) -> type:
        mod = importlib.import_module(self.module)
        return getattr(mod, self.spotter_class)


SPOTTERS: dict[str, SpotterSpec] = {}


def register_spotter(name: str, *, module: str, spotter_class: str):
    """Register a spotter backend lazily."""
    spec = SpotterSpec(module=module, spotter_class=spotter_class)
    SPOTTERS[name] = spec
    return spec


def get_spotter_class(name: str) -> type:
    """Resolve a name to its spotter class (imports torch)."""
    try:
        spec = SPOTTERS[name]
    except KeyError:
        available = ", ".join(sorted(SPOTTERS))
        raise KeyError(f"Unknown spotter backend {name!r}. Available: {available}") from None
    return spec.resolve()


def list_spotters() -> list[str]:
    """List registered spotter names without importing them."""
    return list(SPOTTERS.keys())


# ---------------------------------------------------------------------------
# Cached accessors (replace the former get_pipeline singleton)
# ---------------------------------------------------------------------------

_embedder_cache: dict[tuple, BaseVideoEmbedder | BasePoseEmbedder] = {}
_spotter_cache: dict[tuple, BaseSpotter] = {}
_embedder_lock = threading.Lock()
_spotter_lock = threading.Lock()


def _scalar_kwargs(cfg_cls, device: str, kwargs: dict) -> dict:
    """Keep only kwargs the config declares; inject device."""
    config_fields = {f.name for f in fields(cfg_cls)}
    out = {"device": device, **kwargs}
    return {k: v for k, v in out.items() if v is not None and k in config_fields}


def get_embedder(
    name: str = "signrep", *, device: str = "auto", **config_kwargs
) -> BaseVideoEmbedder | BasePoseEmbedder:
    """Get or create a cached, loaded embedder for ``(name, device, config)``.

    ``"signrep"`` is a :class:`~vlt.embedding.base.BaseVideoEmbedder` (RGB video
    in); ``"signseek"`` is a :class:`~vlt.embedding.base.BasePoseEmbedder`
    (RTMPose keypoints in).

    Construction failures are not cached, so a transient cause can be retried.
    """
    emb_cls, cfg_cls = get_embedder_class(name)
    kwargs = _scalar_kwargs(cfg_cls, device, config_kwargs)
    key = (name, tuple(sorted(kwargs.items())))

    cached = _embedder_cache.get(key)
    if cached is not None:
        return cached
    with _embedder_lock:
        cached = _embedder_cache.get(key)
        if cached is not None:
            return cached
        emb = emb_cls(cfg_cls(**kwargs))
        emb.load()
        _embedder_cache[key] = emb
        return emb


def get_spotter(
    name: str = "signrep",
    *,
    embedder: str | BaseVideoEmbedder | None = None,
    device: str = "auto",
    **config_kwargs,
) -> BaseSpotter:
    """Get or create a cached spotter, wiring in an embedder (shared cached model).

    ``embedder`` defaults to the embedder registered under the spotter's own name,
    so ``get_spotter("signmatch")`` uses the SignMatch model. A spotter with no
    same-named embedder falls back to ``"signrep"``.
    """
    from vlt.embedding.base import BasePoseEmbedder, BaseVideoEmbedder, SpotterConfig

    if embedder is None:
        embedder = name if name in EMBEDDERS else "signrep"

    # Partition kwargs explicitly: spotter-config fields configure the spotter,
    # everything else is forwarded to the embedder (which filters to its own
    # config fields). This keeps the two concerns separated rather than relying
    # on get_embedder silently dropping spotter-only kwargs.
    spotter_fields = {f.name for f in fields(SpotterConfig)}
    spotter_kwargs = {k: v for k, v in config_kwargs.items() if k in spotter_fields}
    embedder_kwargs = {k: v for k, v in config_kwargs.items() if k not in spotter_fields}

    # Reject pose embedders up front (before any model is loaded): spotters consume
    # video windows, which a pose embedder cannot produce.
    if isinstance(embedder, str):
        is_pose = _embedder_spec(embedder).pose
    else:
        is_pose = isinstance(embedder, BasePoseEmbedder)
    if is_pose:
        raise TypeError(
            f"Spotter {name!r} needs a video embedder (a BaseVideoEmbedder such as "
            f"'signrep'), but {embedder if isinstance(embedder, str) else type(embedder).__name__!r} "
            "embeds pose clips rather than video. Use it directly (embed_poses / embed_h5), "
            "or spot per segment with `vlt retrieve POSES.h5 -D DICT --segments SEGMENTS.json` "
            "(Python: SignRetriever.gloss_segments)."
        )

    spotter_cls = get_spotter_class(name)

    emb = (
        embedder
        if isinstance(embedder, BaseVideoEmbedder)
        else get_embedder(embedder, device=device, **embedder_kwargs)
    )
    cfg = SpotterConfig(
        embedder=getattr(emb, "name", "custom"),
        device=device,
        **spotter_kwargs,
    )
    key = (
        name,
        id(emb),
        tuple(
            sorted(
                (k, v) for k, v in spotter_kwargs.items() if not isinstance(v, (dict, list, set))
            )
        ),
    )

    cached = _spotter_cache.get(key)
    if cached is not None:
        return cached
    with _spotter_lock:
        cached = _spotter_cache.get(key)
        if cached is not None:
            return cached
        sp = spotter_cls(embedder=emb, config=cfg)
        _spotter_cache[key] = sp
        return sp


def reset_embedders() -> None:
    """Clear the embedder cache (test helper)."""
    with _embedder_lock:
        _embedder_cache.clear()


def reset_spotters() -> None:
    """Clear the spotter cache (test helper)."""
    with _spotter_lock:
        _spotter_cache.clear()


# ---------------------------------------------------------------------------
# Built-in backends (lazy string coordinates -- no torch import)
# ---------------------------------------------------------------------------

register_embedder(
    "signrep",
    module="vlt.embedding.pipeline",
    embedder_class="SignRepVideoEmbedder",
    config_class="SignRepConfig",
)
register_embedder(
    "signseek",
    module="vlt.embedding.signseek.embedder",
    embedder_class="SignSeekEmbedder",
    config_class="SignSeekEmbedderConfig",
    pose=True,
)
register_spotter(
    "signrep",
    module="vlt.embedding.pipeline",
    spotter_class="SignRepSpotter",
)
register_embedder(
    "signmatch",
    module="vlt.embedding.signmatch.embedder",
    embedder_class="SignMatchVideoEmbedder",
    config_class="SignMatchConfig",
)
register_spotter(
    "signmatch",
    module="vlt.embedding.signmatch.embedder",
    spotter_class="SignMatchSpotter",
)
