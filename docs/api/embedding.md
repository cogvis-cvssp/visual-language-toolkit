# Embedding Module

Video embeddings and similarity search for sign language.

## Overview

`sltk.embedding` provides SignRep video embeddings (a Hiera backbone +
projection heads), a gloss-spotting pipeline, and cross-dataset cosine-similarity
search. The classes are lazily imported, so `from sltk.embedding import ...` does
not load torch until used.

| Use case | Entry point |
|----------|-------------|
| Simple fixed-size video embedding | `SignRepEmbedder` |
| Dictionary extraction + gloss spotting | `SignRepPipeline` / `get_pipeline` |
| Similarity search / nearest neighbours | `SimilaritySearch`, `EmbeddingStore` |

```python
from sltk.embedding import SignRepEmbedder, SimilaritySearch

embedder = SignRepEmbedder()
embedding = embedder.embed_video("video.mp4")   # (512,)

search = SimilaritySearch(embedder)
matches = search.find_similar("query.mp4", top_k=10)
```

---

## SignRep Embedder

Generate fixed-size embeddings from videos or pose sequences.

::: sltk.embedding.signrep
    options:
      members:
        - SignRepEmbedder
        - SignRepConfig

---

## Spotting Pipeline

Extract a dictionary of reference sign embeddings and spot glosses in continuous
video against it.

::: sltk.embedding.pipeline
    options:
      members:
        - SignRepPipeline
        - get_pipeline

---

## Similarity Search

Index datasets, find similar signs, and compute cosine similarity.

::: sltk.embedding.similarity
    options:
      members:
        - SimilaritySearch
        - SimilarityMatch
        - EmbeddingStore
        - compute_cosine_similarity
        - compute_cosine_distance_matrix
