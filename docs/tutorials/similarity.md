# Similarity Search Tutorial

This tutorial covers using VLTK's embedding and similarity search functionality to find similar signs across datasets.

## Overview

The similarity search module enables:

- **Video embedding**: Generate fixed-size representations of sign videos
- **Cross-dataset search**: Find similar signs across different datasets
- **Clustering**: Group similar signs together
- **Retrieval**: Build searchable sign dictionaries

## Prerequisites

```bash
# Install with embedding support
pip install vltk[embedding]
```

## Quick Start

```python
from vltk.embedding import SignRepEmbedder, SimilaritySearch

# Initialize embedder
embedder = SignRepEmbedder()

# Create search index
search = SimilaritySearch(embedder)

# Index a dataset
from vltk.data.datasets import WLASLDataset
dataset = WLASLDataset(root="/path/to/wlasl", split="train")
search.index_dataset(dataset, show_progress=True)

# Search for similar videos
matches = search.find_similar("query_video.mp4", top_k=10)

for match in matches:
    print(f"ID: {match.sample_id}, Score: {match.score:.3f}")
```

## Generating Embeddings

### Single Video

```python
from vltk.embedding import SignRepEmbedder

embedder = SignRepEmbedder()

# From video file
embedding = embedder.embed_video("video.mp4")
print(f"Embedding shape: {embedding.shape}")  # (512,)

# From pose data
from vltk.io import load_poses_h5
poses = load_poses_h5("poses.h5")
embedding = embedder.embed_poses(poses)
```

### Batch Processing

```python
from pathlib import Path

video_paths = list(Path("videos/").glob("*.mp4"))

# Embed batch
embeddings = embedder.embed_batch(
    video_paths,
    show_progress=True,
)
print(f"Batch embeddings: {embeddings.shape}")  # (N, 512)
```

### Configuration

```python
from vltk.embedding import SignRepEmbedder, SignRepConfig

config = SignRepConfig(
    checkpoint_path="/path/to/signrep.pt",
    device="cuda:0",
    embedding_dim=512,
)

embedder = SignRepEmbedder(config)
```

## Embedding Storage

Store embeddings for later retrieval:

```python
from vltk.embedding import EmbeddingStore

# Create store
store = EmbeddingStore("embeddings.h5")

# Add embeddings
store.add(
    video_id="video_001",
    embedding=embedding,
    metadata={"gloss": "HELLO", "dataset": "wlasl"},
)

# Add batch
store.add_batch(
    video_ids=video_ids,
    embeddings=embeddings,
    metadata_list=metadata_list,
)

# Save to disk
store.save()
```

### Retrieving Embeddings

```python
# Load existing store
store = EmbeddingStore.load("embeddings.h5")

# Get single embedding
embedding = store.get("video_001")

# Get with metadata
embedding, metadata = store.get("video_001", return_metadata=True)

# List all IDs
all_ids = store.list_ids()
print(f"Store contains {len(all_ids)} embeddings")
```

## Similarity Search

### Building the Index

```python
from vltk.embedding import SignRepEmbedder, SimilaritySearch
from vltk.data.datasets import WLASLDataset

embedder = SignRepEmbedder()
search = SimilaritySearch(embedder)

# Index entire dataset
dataset = WLASLDataset(root="/path/to/wlasl")
search.index_dataset(dataset, show_progress=True)

print(f"Indexed {len(search)} samples")
```

### Searching

```python
# Search by video
matches = search.find_similar(
    query="query_video.mp4",
    top_k=10,
)

for match in matches:
    print(f"ID: {match.sample_id}")
    print(f"Score: {match.score:.3f}")
    print(f"Gloss: {match.metadata.get('gloss')}")
    print()
```

### Search with Filters

```python
# Filter by dataset
matches = search.find_similar(
    query="query.mp4",
    top_k=10,
    datasets=["wlasl"],  # Only search WLASL
)

# Exclude query video
matches = search.find_similar(
    query="query.mp4",
    top_k=10,
    exclude_self=True,
)
```

## Cross-Dataset Search

Find similar signs across multiple datasets:

```python
from vltk.embedding import SimilaritySearch
from vltk.data.datasets import WLASLDataset, ASLCitizenDataset

# Initialize
embedder = SignRepEmbedder()
search = SimilaritySearch(embedder)

# Index multiple datasets with prefixes
datasets = {
    "wlasl": WLASLDataset(root="/path/to/wlasl"),
    "asl_citizen": ASLCitizenDataset(root="/path/to/asl_citizen"),
}

for name, dataset in datasets.items():
    search.index_dataset(dataset, prefix=name)
    print(f"Indexed {name}: {len(dataset)} samples")

# Cross-dataset search
matches = search.find_similar("wlasl_video.mp4", top_k=20)

# Group by dataset
wlasl_matches = [m for m in matches if m.sample_id.startswith("wlasl")]
citizen_matches = [m for m in matches if m.sample_id.startswith("asl_citizen")]

print(f"WLASL matches: {len(wlasl_matches)}")
print(f"ASL Citizen matches: {len(citizen_matches)}")
```

## Computing Similarity

### Cosine Similarity

```python
from vltk.embedding import compute_cosine_similarity

# Pairwise similarity
similarity = compute_cosine_similarity(embedding_a, embedding_b)
print(f"Similarity: {similarity:.3f}")

# Batch similarity matrix
similarity_matrix = compute_cosine_similarity(
    embeddings_a,  # (N, D)
    embeddings_b,  # (M, D)
)
print(f"Matrix shape: {similarity_matrix.shape}")  # (N, M)
```

### Other Metrics

```python
from vltk.embedding import (
    compute_euclidean_distance,
    compute_dtw_distance,
)

# Euclidean distance
dist = compute_euclidean_distance(emb_a, emb_b)

# Dynamic Time Warping (for sequences)
dtw_dist = compute_dtw_distance(seq_a, seq_b)
```

## Clustering Similar Signs

```python
from vltk.embedding import EmbeddingStore
from vltk.analysis import cluster_embeddings, reduce_dimensions
import numpy as np

# Load embeddings
store = EmbeddingStore.load("embeddings.h5")
ids = store.list_ids()
embeddings = np.array([store.get(id)[0] for id in ids])

# Cluster
result = cluster_embeddings(
    embeddings,
    ids,
    method="hdbscan",
    min_cluster_size=5,
)

print(f"Found {result.n_clusters} clusters")
print(f"Noise points: {result.n_noise}")

# Analyze clusters
for cluster_id in range(result.n_clusters):
    samples = result.get_cluster_samples(cluster_id)
    print(f"Cluster {cluster_id}: {len(samples)} samples")
```

### Visualization

```python
from vltk.visualisation import plot_embedding_clusters

# Reduce to 2D
reduced = reduce_dimensions(
    embeddings,
    n_components=2,
    method="umap",
)

# Plot
fig = plot_embedding_clusters(
    reduced,
    labels=result.labels,
    sample_ids=ids,
    title="Sign Clusters",
)
fig.savefig("clusters.png")
```

## Persisting the Index

### Save Index

```python
# Save embeddings and metadata
search.save("search_index.h5")
```

### Load Index

```python
# Load existing index
embedder = SignRepEmbedder()
search = SimilaritySearch.load("search_index.h5", embedder)

# Continue searching
matches = search.find_similar("new_query.mp4", top_k=10)
```

## Building a Sign Dictionary

Create a searchable sign dictionary:

```python
from vltk.embedding import SignRepEmbedder, EmbeddingStore, SimilaritySearch
from pathlib import Path

class SignDictionary:
    def __init__(self, index_path: str):
        self.embedder = SignRepEmbedder()
        self.store = EmbeddingStore.load(index_path) if Path(index_path).exists() else EmbeddingStore(index_path)
        self.search = SimilaritySearch(self.embedder, store=self.store)

    def add_sign(self, video_path: str, gloss: str, **metadata):
        """Add a sign to the dictionary."""
        embedding = self.embedder.embed_video(video_path)
        video_id = Path(video_path).stem

        self.store.add(video_id, embedding, metadata={
            "gloss": gloss,
            "video_path": str(video_path),
            **metadata,
        })

    def find_similar(self, video_path: str, top_k: int = 10):
        """Find similar signs."""
        return self.search.find_similar(video_path, top_k=top_k)

    def lookup_gloss(self, gloss: str, top_k: int = 5):
        """Find examples of a specific gloss."""
        results = []
        for vid_id in self.store.list_ids():
            _, meta = self.store.get(vid_id, return_metadata=True)
            if meta.get("gloss", "").upper() == gloss.upper():
                results.append((vid_id, meta))
                if len(results) >= top_k:
                    break
        return results

    def save(self):
        self.store.save()

# Usage
dictionary = SignDictionary("sign_dictionary.h5")

# Add signs
dictionary.add_sign("videos/hello.mp4", "HELLO", signer="A1")
dictionary.add_sign("videos/world.mp4", "WORLD", signer="A1")

# Search
matches = dictionary.find_similar("unknown_sign.mp4")
for match in matches:
    print(f"Possible gloss: {match.metadata.get('gloss')} ({match.score:.3f})")

# Save
dictionary.save()
```

## REST API Integration

Use similarity search via the REST API:

```python
import requests

BASE_URL = "http://localhost:8000"

# Search for similar videos
response = requests.post(f"{BASE_URL}/api/similarity/search", json={
    "video_path": "/path/to/query.mp4",
    "top_k": 10,
    "target_datasets": ["wlasl", "asl_citizen"],
})

matches = response.json()["matches"]
for match in matches:
    print(f"{match['sample_id']}: {match['score']:.3f}")
```

## Best Practices

1. **Pre-compute embeddings**: Index datasets offline for fast search
2. **Use appropriate batch sizes**: Balance memory and speed
3. **Filter by metadata**: Use dataset/gloss filters to narrow results
4. **Validate matches**: High similarity doesn't guarantee same meaning

## Next Steps

After similarity search:

1. **Build applications**: Create sign lookup tools
2. **Cross-dataset analysis**: Compare sign production across datasets
3. **Sign verification**: Use similarity for annotation validation
