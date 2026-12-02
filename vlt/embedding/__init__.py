"""
Sign language video embedding and gloss spotting.

Two registry-driven extension points (mirroring pose extraction):

* **Embedders** turn video (``BaseVideoEmbedder``) or RTMPose pose clips
  (``BasePoseEmbedder``) into vectors, via ``register_embedder``; the reference
  backends are ``"signrep"`` (``SignRepVideoEmbedder``) and ``"signseek"``
  (``SignSeekEmbedder``).
* **Spotters** match segments against a dictionary — ``BaseSpotter`` +
  ``register_spotter``; the reference backend is ``"signrep"`` (``SignRepSpotter``).

``"signmatch"`` registers both too; its :class:`~vlt.embedding.signmatch.SignMatcher`
is the high-level way to match dictionary clips to continuous video.

Example:
    from vlt.embedding import get_spotter, get_embedder

    spotter = get_spotter("signrep")                 # cached; loads the model once
    result = spotter.spot_from_video("video.mp4", "segments.json", ["dict/"])

    embedder = get_embedder("signrep")
    vec = embedder.embed_video("clip.mp4")           # duck-typed; drives SimilaritySearch

    pose_embedder = get_embedder("signseek")         # RTMPose poses, not video
    vec = pose_embedder.embed_poses(keypoints)       # (T, 133, 3) x, y, conf -> (128,)
"""

# Torch-free eager imports (base + registry + signrep config do not import torch).
from vlt.embedding.base import (
    BasePoseEmbedder,
    BaseSpotter,
    BaseVideoEmbedder,
    SpotterConfig,
)
from vlt.embedding.registry import (
    EMBEDDERS,
    SPOTTERS,
    get_embedder,
    get_embedder_class,
    get_spotter,
    get_spotter_class,
    list_embedders,
    list_spotters,
    register_embedder,
    register_spotter,
    reset_embedders,
    reset_spotters,
)
from vlt.embedding.signmatch.config import SignMatchConfig
from vlt.embedding.signrep import SignRepConfig

__all__ = [
    # Base classes + registries
    "BaseVideoEmbedder",
    "BasePoseEmbedder",
    "BaseSpotter",
    "SpotterConfig",
    "register_embedder",
    "register_spotter",
    "get_embedder",
    "get_spotter",
    "get_embedder_class",
    "get_spotter_class",
    "list_embedders",
    "list_spotters",
    "reset_embedders",
    "reset_spotters",
    "EMBEDDERS",
    "SPOTTERS",
    # Config
    "SignRepConfig",
    "SignMatchConfig",
    # Default backends (lazy — pull torch)
    "SignRepVideoEmbedder",
    "SignRepSpotter",
    "SignMatchVideoEmbedder",
    "SignMatchSpotter",
    "SignMatcher",
    "SignSeekEmbedder",
    "SignSeekEmbedderConfig",
    # Spotting primitives (lazy)
    "DictionaryResult",
    "ContinuousResult",
    "DictionaryIndex",
    "SegmentMatch",
    "SpottingResult",
    "POOLING_METHODS",
    "SEGMENT_POOLING",
    # Similarity layer (lazy)
    "SimilaritySearch",
    "SimilarityMatch",
    "EmbeddingStore",
    "compute_cosine_similarity",
    # Model architecture (lazy)
    "SignRepModel",
    "Hiera",
    "MaskedAutoencoderHiera",
    "ProjectionModel",
    "Transformation",
]


def __getattr__(name):
    """Lazily import torch-dependent symbols so ``import vlt`` stays torch-free."""
    if name in ("SignRepVideoEmbedder", "SignRepSpotter"):
        from vlt.embedding.pipeline import SignRepSpotter, SignRepVideoEmbedder

        return locals()[name]

    if name in ("SignMatchVideoEmbedder", "SignMatchSpotter", "SignMatcher"):
        import vlt.embedding.signmatch as signmatch

        return getattr(signmatch, name)
    if name in ("SignSeekEmbedder", "SignSeekEmbedderConfig"):
        from vlt.embedding.signseek.embedder import SignSeekEmbedder, SignSeekEmbedderConfig

        return locals()[name]

    if name in (
        "POOLING_METHODS",
        "SEGMENT_POOLING",
        "ContinuousResult",
        "DictionaryIndex",
        "DictionaryResult",
        "SegmentMatch",
        "SpottingResult",
    ):
        from vlt.embedding.spotting_core import (
            POOLING_METHODS,
            SEGMENT_POOLING,
            ContinuousResult,
            DictionaryIndex,
            DictionaryResult,
            SegmentMatch,
            SpottingResult,
        )

        return locals()[name]

    if name in (
        "EmbeddingStore",
        "SimilarityMatch",
        "SimilaritySearch",
        "compute_cosine_similarity",
    ):
        from vlt.embedding.similarity import (
            EmbeddingStore,
            SimilarityMatch,
            SimilaritySearch,
            compute_cosine_similarity,
        )

        return locals()[name]

    if name in (
        "Hiera",
        "MaskedAutoencoderHiera",
        "ProjectionModel",
        "SignRepModel",
        "Transformation",
    ):
        from vlt.embedding.signrep_models import (
            Hiera,
            MaskedAutoencoderHiera,
            ProjectionModel,
            SignRepModel,
            Transformation,
        )

        return locals()[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
