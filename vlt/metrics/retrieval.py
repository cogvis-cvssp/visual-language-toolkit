# Ported from SignSeek (https://github.com/sobhanasasi/SignSeek, commit e5b5151):
# utils/retrieval.py (evaluate_retrieval).
"""Dictionary-retrieval metrics (ASL-Citizen protocol).

Given query embeddings and a labelled gallery (the "dictionary"), each query ranks
the gallery's *classes*; a class scores the **maximum** cosine similarity over its
gallery clips (Desai et al., 2024). With ``rank`` the 0-based position of the
query's true class:

* ``R@K`` = mean(rank < K)
* ``MRR`` = mean(1 / (rank + 1))
* ``DCG`` = mean(1 / log2(rank + 2))

All are fractions in ``[0, 1]`` (higher is better), consistent with the other
fraction-scale metrics in :data:`vlt.metrics.registry.METRIC_INFO`. A query whose
class is absent from the gallery counts as a miss but stays in the denominator.
Numpy only.
"""

from __future__ import annotations

import numbers
from collections.abc import Sequence

import numpy as np

_CHUNK = 1024  # queries per similarity block, bounds the (chunk, gallery) matrix


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


def _is_numeric(labels: np.ndarray) -> bool:
    """Whether the labels are numbers; object arrays (pandas, JSON) are judged by
    their elements, so ``dtype=object`` integers still match integer labels."""
    if labels.dtype.kind == "O":
        return labels.size > 0 and all(isinstance(x, numbers.Number) for x in labels.ravel())
    return labels.dtype.kind in "biuf"


def _check(name: str, emb: np.ndarray, labels: Sequence) -> np.ndarray:
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"{name} embeddings must have shape (N, D) with N >= 1, got {arr.shape}")
    if len(labels) != arr.shape[0]:
        raise ValueError(f"{name}: {arr.shape[0]} embeddings but {len(labels)} labels")
    return arr


def class_ranks(
    query_emb: np.ndarray,
    query_labels: Sequence,
    gallery_emb: np.ndarray,
    gallery_labels: Sequence,
) -> np.ndarray:
    """0-based rank of each query's true class among the gallery classes.

    Classes are ranked by descending max cosine similarity over their gallery
    clips; equal scores keep class order (``np.unique`` order), so ranks are
    deterministic. Queries whose class is not in the gallery get ``-1``.

    Returns:
        ``(N_query,)`` int array.
    """
    queries = _l2_normalise(_check("query", query_emb, query_labels))
    gallery = _l2_normalise(_check("gallery", gallery_emb, gallery_labels))
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"query and gallery dimensions differ: {queries.shape[1]} vs {gallery.shape[1]}"
        )

    classes, gallery_class = np.unique(np.asarray(gallery_labels), return_inverse=True)
    query_labels_arr = np.asarray(query_labels)
    if _is_numeric(classes) != _is_numeric(query_labels_arr):
        raise ValueError(
            f"query labels ({query_labels_arr.dtype}) and gallery labels ({classes.dtype}) "
            "are of different kinds (numbers vs strings), so no class could match; "
            "convert one side"
        )
    # position of each query's class in `classes`, or -1 when absent
    pos = np.searchsorted(classes, query_labels_arr).clip(max=len(classes) - 1)
    present = classes[pos] == query_labels_arr
    true_class = np.where(present, pos, -1)

    # Group gallery columns by class so a segmented max gives the per-class score.
    order = np.argsort(gallery_class, kind="stable")
    gallery_sorted = gallery[order]
    starts = np.searchsorted(gallery_class[order], np.arange(len(classes)))

    ranks = np.full(len(queries), -1, dtype=np.int64)
    for lo in range(0, len(queries), _CHUNK):
        sim = queries[lo : lo + _CHUNK] @ gallery_sorted.T  # (chunk, N_gallery)
        class_sim = np.maximum.reduceat(sim, starts, axis=1)  # (chunk, N_classes)
        ranking = np.argsort(-class_sim, axis=1, kind="stable")  # best class first
        for row, cls in enumerate(true_class[lo : lo + _CHUNK]):
            if cls >= 0:
                ranks[lo + row] = int(np.nonzero(ranking[row] == cls)[0][0])
    return ranks


def class_retrieval_metrics(
    query_emb: np.ndarray,
    query_labels: Sequence,
    gallery_emb: np.ndarray,
    gallery_labels: Sequence,
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Class-level retrieval metrics under the ASL-Citizen protocol.

    Args:
        query_emb: ``(N_query, D)`` query embeddings (L2-normalised internally).
        query_labels: ``N_query`` class labels (any sortable, comparable type).
        gallery_emb: ``(N_gallery, D)`` dictionary embeddings.
        gallery_labels: ``N_gallery`` class labels.
        ks: Cut-offs for ``R@K``.

    Returns:
        ``{"R@1": ..., "R@5": ..., "R@10": ..., "MRR": ..., "DCG": ...}``, fractions
        in ``[0, 1]`` (one ``R@K`` per entry of ``ks``).
    """
    if any(int(k) < 1 for k in ks):
        raise ValueError(f"ks must be positive integers, got {tuple(ks)}")
    ranks = class_ranks(query_emb, query_labels, gallery_emb, gallery_labels)
    found = ranks >= 0
    n = len(ranks)

    metrics = {f"R@{int(k)}": float(np.sum(found & (ranks < k)) / n) for k in ks}
    safe = np.where(found, ranks, 0).astype(np.float64)
    metrics["MRR"] = float(np.sum(np.where(found, 1.0 / (safe + 1.0), 0.0)) / n)
    metrics["DCG"] = float(np.sum(np.where(found, 1.0 / np.log2(safe + 2.0), 0.0)) / n)
    return metrics
