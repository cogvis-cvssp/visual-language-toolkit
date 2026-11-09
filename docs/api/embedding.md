# Embedding Module

Video embeddings and similarity search for sign language.

## Overview

`sltk.embedding` provides SignRep video embeddings (a Hiera backbone +
projection heads), a gloss-spotting pipeline, and cross-dataset cosine-similarity
search. The classes are lazily imported, so `from sltk.embedding import ...` does
not load torch until used.

Two registry-driven backends (mirroring extraction): an **embedder** turns video
into vectors; a **spotter** matches segments against a dictionary using an
embedder. The reference backend is `"signrep"` for both; `"signmatch"` is the
second.

| Use case | Entry point |
|----------|-------------|
| Embed a clip into one vector | `get_embedder("signrep").embed_video(...)` |
| Dictionary extraction + gloss spotting | `get_spotter("signrep")` |
| Match dictionary clips to continuous video | `SignMatcher` ([tutorial](../tutorials/signmatch.md)) |
| Similarity search / nearest neighbours | `SimilaritySearch`, `EmbeddingStore` |

| Backend | Window | Dim | Dictionary clip vector | Activity probs |
|---------|--------|-----|------------------------|----------------|
| `signrep` | 16 frames | 768 | Pooled windows (`middle`, `mean_pool`, `max_pool`) | Yes |
| `signmatch` | 32 frames | 512 | Learned LSTM dictionary head | No |

```python
from sltk.embedding import get_embedder, get_spotter, SimilaritySearch

embedder = get_embedder("signrep")               # cached; loads the model once
embedding = embedder.embed_video("video.mp4")    # (768,)

search = SimilaritySearch(embedder)
matches = search.find_similar("query.mp4", top_k=10)

spotter = get_spotter("signrep")
result = spotter.spot_from_video("video.mp4", "segments.json", ["dict/"])
```

Add a new embedder/spotter with `register_embedder` / `register_spotter` — see
[Extending SLTK](../extending.md#new-spotter-embedding-backend).

---

## Base classes, registries & cached accessors

::: sltk.embedding.base
    options:
      members:
        - BaseVideoEmbedder
        - BaseSpotter
        - SpotterConfig

::: sltk.embedding.registry
    options:
      members:
        - get_embedder
        - get_spotter
        - register_embedder
        - register_spotter
        - list_embedders
        - list_spotters

---

## SignRep backend

`SignRepConfig` configures the embedder; `SignRepVideoEmbedder` owns the model
and extraction; `SignRepSpotter` does dictionary build + matching.

::: sltk.embedding.signrep
    options:
      members:
        - SignRepConfig

::: sltk.embedding.pipeline
    options:
      members:
        - SignRepVideoEmbedder
        - SignRepSpotter

---

## SignMatch backend

`SignMatcher` is the high-level accessor; `SignMatchVideoEmbedder` owns the model
and both branches; `SignMatchSpotter` reuses `SignRepSpotter`'s matching with
SignMatch's dictionary head. See the [SignMatch tutorial](../tutorials/signmatch.md).

::: sltk.embedding.signmatch.matcher
    options:
      members:
        - SignMatcher
        - GlossMatch
        - SignHit

::: sltk.embedding.signmatch.config
    options:
      members:
        - SignMatchConfig

::: sltk.embedding.signmatch.embedder
    options:
      members:
        - SignMatchVideoEmbedder
        - SignMatchSpotter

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
