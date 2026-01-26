"""
Clustering and embedding analysis tools.
"""

from typing import List, Optional, Tuple, Literal
from dataclasses import dataclass
import numpy as np


@dataclass
class ClusteringResult:
    """Results from clustering analysis."""

    embeddings: np.ndarray  # (N, D) original embeddings
    projections: np.ndarray  # (N, 2) or (N, 3) reduced projections
    cluster_ids: np.ndarray  # (N,) cluster assignments (-1 = noise)
    sample_ids: List[str]  # Sample identifiers
    labels: Optional[List[str]] = None  # Optional ground truth labels

    @property
    def num_clusters(self) -> int:
        """Number of clusters (excluding noise points)."""
        unique = set(self.cluster_ids)
        return len(unique) - (1 if -1 in unique else 0)

    @property
    def num_samples(self) -> int:
        return len(self.sample_ids)

    def get_cluster(self, cluster_id: int) -> Tuple[np.ndarray, List[str]]:
        """Get embeddings and IDs for a specific cluster."""
        mask = self.cluster_ids == cluster_id
        return (
            self.embeddings[mask],
            [sid for sid, m in zip(self.sample_ids, mask) if m],
        )

    def get_noise_points(self) -> Tuple[np.ndarray, List[str]]:
        """Get embeddings and IDs for noise points (cluster_id = -1)."""
        return self.get_cluster(-1)

    def cluster_sizes(self) -> dict[int, int]:
        """Get size of each cluster."""
        unique, counts = np.unique(self.cluster_ids, return_counts=True)
        return dict(zip(unique.tolist(), counts.tolist()))

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas required: pip install pandas")

        data = {
            "sample_id": self.sample_ids,
            "cluster_id": self.cluster_ids.tolist(),
        }

        # Add projection coordinates
        for i in range(self.projections.shape[1]):
            data[f"proj_{i}"] = self.projections[:, i].tolist()

        if self.labels is not None:
            data["label"] = self.labels

        return pd.DataFrame(data)


def cluster_embeddings(
    embeddings: np.ndarray,
    sample_ids: List[str],
    method: Literal["hdbscan", "kmeans", "agglomerative"] = "hdbscan",
    n_clusters: Optional[int] = None,
    projection: Literal["umap", "tsne", "pca"] = "umap",
    projection_dim: int = 2,
    labels: Optional[List[str]] = None,
    **kwargs,
) -> ClusteringResult:
    """
    Cluster embeddings and compute 2D/3D projections for visualization.

    Args:
        embeddings: (N, D) array of embeddings
        sample_ids: List of sample identifiers
        method: Clustering method ('hdbscan', 'kmeans', 'agglomerative')
        n_clusters: Number of clusters (required for kmeans/agglomerative)
        projection: Dimensionality reduction method
        projection_dim: Output dimensions (2 or 3)
        labels: Optional ground truth labels
        **kwargs: Additional arguments for clustering/projection

    Returns:
        ClusteringResult with projections and cluster assignments

    Example:
        >>> embeddings = np.random.randn(100, 256)
        >>> ids = [f"sample_{i}" for i in range(100)]
        >>> result = cluster_embeddings(embeddings, ids)
        >>> print(f"Found {result.num_clusters} clusters")
    """
    # Compute projections
    projections = reduce_dimensions(
        embeddings,
        method=projection,
        n_components=projection_dim,
        **kwargs.get("projection_params", {}),
    )

    # Clustering
    cluster_ids = _cluster(
        embeddings,
        method=method,
        n_clusters=n_clusters,
        **kwargs.get("cluster_params", {}),
    )

    return ClusteringResult(
        embeddings=embeddings,
        projections=projections,
        cluster_ids=cluster_ids,
        sample_ids=sample_ids,
        labels=labels,
    )


def find_similar(
    query: np.ndarray,
    database: np.ndarray,
    sample_ids: List[str],
    k: int = 5,
    metric: str = "cosine",
) -> List[Tuple[str, float]]:
    """
    Find k most similar samples to query.

    Args:
        query: (D,) or (1, D) query embedding
        database: (N, D) database embeddings
        sample_ids: List of database sample IDs
        k: Number of neighbors to return
        metric: Distance metric ('cosine', 'euclidean')

    Returns:
        List of (sample_id, distance) tuples, sorted by distance

    Example:
        >>> query = embeddings[0]
        >>> similar = find_similar(query, embeddings, ids, k=5)
        >>> for sample_id, distance in similar:
        ...     print(f"{sample_id}: {distance:.3f}")
    """
    try:
        from sklearn.neighbors import NearestNeighbors
    except ImportError:
        raise ImportError("scikit-learn required: pip install vltk[analysis]")

    query = np.atleast_2d(query)

    nn = NearestNeighbors(n_neighbors=min(k, len(database)), metric=metric)
    nn.fit(database)

    distances, indices = nn.kneighbors(query)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append((sample_ids[idx], float(dist)))

    return results


def reduce_dimensions(
    embeddings: np.ndarray,
    method: Literal["umap", "tsne", "pca"] = "umap",
    n_components: int = 2,
    **kwargs,
) -> np.ndarray:
    """
    Reduce embedding dimensions for visualization.

    Args:
        embeddings: (N, D) embeddings
        method: Reduction method
        n_components: Output dimensions
        **kwargs: Method-specific parameters

    Returns:
        (N, n_components) projected embeddings
    """
    if method == "umap":
        try:
            import umap
        except ImportError:
            raise ImportError("umap-learn required: pip install vltk[analysis]")

        defaults = {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"}
        defaults.update(kwargs)

        reducer = umap.UMAP(n_components=n_components, **defaults)
        return reducer.fit_transform(embeddings)

    elif method == "tsne":
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            raise ImportError("scikit-learn required: pip install vltk[analysis]")

        defaults = {"perplexity": min(30, len(embeddings) - 1), "n_iter": 1000}
        defaults.update(kwargs)

        reducer = TSNE(n_components=n_components, **defaults)
        return reducer.fit_transform(embeddings)

    elif method == "pca":
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            raise ImportError("scikit-learn required: pip install vltk[analysis]")

        reducer = PCA(n_components=n_components, **kwargs)
        return reducer.fit_transform(embeddings)

    else:
        raise ValueError(f"Unknown method: {method}")


def _cluster(
    embeddings: np.ndarray,
    method: str,
    n_clusters: Optional[int],
    **kwargs,
) -> np.ndarray:
    """Perform clustering."""
    if method == "hdbscan":
        try:
            import hdbscan
        except ImportError:
            raise ImportError("hdbscan required: pip install vltk[analysis]")

        defaults = {"min_cluster_size": 5}
        defaults.update(kwargs)

        clusterer = hdbscan.HDBSCAN(**defaults)
        return clusterer.fit_predict(embeddings)

    elif method == "kmeans":
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            raise ImportError("scikit-learn required: pip install vltk[analysis]")

        if n_clusters is None:
            raise ValueError("n_clusters required for kmeans")

        clusterer = KMeans(n_clusters=n_clusters, random_state=42, **kwargs)
        return clusterer.fit_predict(embeddings)

    elif method == "agglomerative":
        try:
            from sklearn.cluster import AgglomerativeClustering
        except ImportError:
            raise ImportError("scikit-learn required: pip install vltk[analysis]")

        if n_clusters is None:
            raise ValueError("n_clusters required for agglomerative")

        clusterer = AgglomerativeClustering(n_clusters=n_clusters, **kwargs)
        return clusterer.fit_predict(embeddings)

    else:
        raise ValueError(f"Unknown clustering method: {method}")
