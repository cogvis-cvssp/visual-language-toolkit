"""
Sign language video embedding and similarity search.

This module provides:
- SignRep model wrapper for computing video embeddings
- Cross-dataset similarity search using cosine similarity
- Pre-computed embedding stores and caching
- Self-contained SignRep model architecture (Hiera backbone + projection heads)

Example:
    from vltk.embedding import SignRepEmbedder, SimilaritySearch

    # Compute embeddings
    embedder = SignRepEmbedder()
    embedding = embedder.embed_video("video.mp4")

    # Find similar videos across datasets
    search = SimilaritySearch(embedder)
    matches = search.find_similar("query_video.mp4", datasets=["wlasl", "bslcp"])

    # Direct access to model architecture
    from vltk.embedding.signrep_models import SignRepModel, Transformation
"""

from vltk.embedding.signrep import SignRepConfig, SignRepEmbedder
from vltk.embedding.similarity import (
    EmbeddingStore,
    SimilarityMatch,
    SimilaritySearch,
    compute_cosine_similarity,
)

# Also expose the model architecture for advanced usage
from vltk.embedding.signrep_models import (
    SignRepModel,
    Hiera,
    MaskedAutoencoderHiera,
    ProjectionModel,
    Transformation,
)

__all__ = [
    # High-level API
    "SignRepEmbedder",
    "SignRepConfig",
    "SimilaritySearch",
    "SimilarityMatch",
    "EmbeddingStore",
    "compute_cosine_similarity",
    # Model architecture
    "SignRepModel",
    "Hiera",
    "MaskedAutoencoderHiera",
    "ProjectionModel",
    "Transformation",
]
