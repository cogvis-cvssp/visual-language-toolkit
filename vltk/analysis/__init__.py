"""
Analysis tools for sign language research.

Includes clustering, dimensionality reduction, dataset comparison,
and lexical statistics.
"""

from vltk.analysis.clustering import (
    cluster_embeddings,
    find_similar,
    reduce_dimensions,
    ClusteringResult,
)
from vltk.analysis.datasets import (
    lexical_statistics,
    compare_datasets,
    pos_analysis,
    vocabulary_growth,
    LexicalStatistics,
    DatasetComparison,
)

__all__ = [
    # Clustering
    "cluster_embeddings",
    "find_similar",
    "reduce_dimensions",
    "ClusteringResult",
    # Dataset analysis
    "lexical_statistics",
    "compare_datasets",
    "pos_analysis",
    "vocabulary_growth",
    "LexicalStatistics",
    "DatasetComparison",
]
