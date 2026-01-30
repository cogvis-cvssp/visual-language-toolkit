# Embedding Module

Video embeddings and similarity search for sign language.

## SignRep Embedder

Generate fixed-size embeddings from sign language videos.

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

### Basic Usage

```python
from vltk.embedding import SignRepEmbedder

# Initialize with default config
embedder = SignRepEmbedder()

# Generate embedding from video
embedding = embedder.embed_video("video.mp4")
print(f"Embedding shape: {embedding.shape}")  # (512,)

# Generate from poses
from vltk.data import PoseSequence
poses = PoseSequence.load("poses.h5", format="mediapipe", fps=25.0)
embedding = embedder.embed_poses(poses)

# Batch processing
embeddings = embedder.embed_batch(video_paths, show_progress=True)
print(f"Batch shape: {embeddings.shape}")  # (N, 512)
```

### Embedding Store

Persist embeddings for later use:

```python
from vltk.embedding import EmbeddingStore

# Create store
store = EmbeddingStore("embeddings.h5")

# Add embeddings
store.add("video_001", embedding, metadata={"gloss": "HELLO"})
store.add_batch(video_ids, embeddings, metadata_list=metadata)

# Retrieve
emb = store.get("video_001")
emb, meta = store.get("video_001")  # With metadata

# List contents
video_ids = store.list_ids()

# Save/Load
store.save()
store = EmbeddingStore.load("embeddings.h5")
```

---

## Similarity Search

Find similar signs across datasets.

### Basic Search

```python
from vltk.embedding import SignRepEmbedder, SimilaritySearch

# Initialize
embedder = SignRepEmbedder()
search = SimilaritySearch(embedder)

# Index a dataset
from vltk.data.datasets import WLASLDataset
dataset = WLASLDataset(root="/path/to/wlasl", split="train")
search.index_dataset(dataset, show_progress=True)

# Search by video
matches = search.find_similar("query.mp4", top_k=10)

for match in matches:
    print(f"ID: {match.sample_id}")
    print(f"Score: {match.score:.3f}")
    print(f"Gloss: {match.metadata.get('gloss')}")
```

### Cross-Dataset Search

```python
from vltk.embedding import SimilaritySearch

# Index multiple datasets
search = SimilaritySearch(embedder)

datasets = {
    "wlasl": WLASLDataset(root="/path/to/wlasl"),
    "asl_citizen": ASLCitizenDataset(root="/path/to/asl_citizen"),
}

for name, dataset in datasets.items():
    search.index_dataset(dataset, prefix=name)

# Search across all
matches = search.find_similar("query.mp4", top_k=20)

# Filter by dataset
wlasl_matches = [m for m in matches if m.sample_id.startswith("wlasl")]
```

### Similarity Matrix

```python
from vltk.embedding import compute_cosine_similarity

# Compute pairwise similarities
similarity_matrix = compute_cosine_similarity(embeddings_a, embeddings_b)
print(f"Shape: {similarity_matrix.shape}")  # (N, M)

# Self-similarity
self_sim = compute_cosine_similarity(embeddings, embeddings)
```

### Nearest Neighbors

```python
from vltk.embedding import SimilaritySearch

# Configure number of neighbors
search = SimilaritySearch(embedder)
search.index_dataset(dataset)

# Find k-nearest neighbors
neighbors = search.find_neighbors(query_embedding, k=10)

# Batch queries
all_neighbors = search.find_neighbors_batch(query_embeddings, k=5)
```

---

## Distance Metrics

### Available Metrics

| Metric | Function | Description |
|--------|----------|-------------|
| Cosine | `compute_cosine_similarity` | Cosine similarity (1 = identical) |
| Euclidean | `compute_euclidean_distance` | L2 distance |
| DTW | `compute_dtw_distance` | Dynamic Time Warping |

### Usage

```python
from vltk.embedding import (
    compute_cosine_similarity,
    compute_euclidean_distance,
    compute_dtw_distance,
)

# Cosine similarity
sim = compute_cosine_similarity(emb_a, emb_b)

# Euclidean distance
dist = compute_euclidean_distance(emb_a, emb_b)

# DTW for sequences
dtw_dist = compute_dtw_distance(seq_a, seq_b)
```

---

## Common Patterns

### Building a Search Index

```python
from vltk.embedding import SignRepEmbedder, SimilaritySearch, EmbeddingStore

# Initialize
embedder = SignRepEmbedder()
store = EmbeddingStore("embeddings.h5")

# Index dataset
for sample in dataset:
    if sample.has_video():
        embedding = embedder.embed_video(sample.video_path)
        store.add(sample.id, embedding, metadata={
            "gloss": sample.glosses[0] if sample.glosses else None,
            "dataset": sample.dataset,
        })

store.save()

# Later: load and search
store = EmbeddingStore.load("embeddings.h5")
search = SimilaritySearch(embedder, store=store)
matches = search.find_similar("query.mp4", top_k=10)
```

### Clustering Similar Signs

```python
from vltk.embedding import SignRepEmbedder, EmbeddingStore
from vltk.analysis import cluster_embeddings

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

# Analyze clusters
for i in range(result.n_clusters):
    samples = result.get_cluster_samples(i)
    print(f"Cluster {i}: {len(samples)} samples")
```
