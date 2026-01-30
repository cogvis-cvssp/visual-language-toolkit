# Analysis Module

Linguistic analysis and corpus tools for sign language data.

## Linguistic Analysis

### Concordance (KWIC)

Build Key Word In Context views:

```python
from vltk.analysis import build_concordance
from vltk.io import read_eaf

# Load segments from files
segments_by_file = {}
for eaf_path in eaf_files:
    segments_by_file[eaf_path.stem] = list(read_eaf(eaf_path))

# Build concordance
concordance = build_concordance(
    segments_by_file,
    target_gloss="HELLO",
    context_window=3,      # Signs before/after
    case_sensitive=False,
)

# Display results
for line in concordance:
    print(line.to_kwic_string())
    # GOOD MORNING ... [HELLO] ... HOW ARE-YOU

# Access details
for line in concordance:
    print(f"Left: {[s.label for s in line.left_context]}")
    print(f"Target: {line.target.label}")
    print(f"Right: {[s.label for s in line.right_context]}")
    print(f"Source: {line.source_file} at {line.timestamp}s")
```

### Co-occurrence Analysis

Find collocates (words that appear near target):

```python
from vltk.analysis import analyze_cooccurrence

result = analyze_cooccurrence(
    segments_by_file,
    target_gloss="THANK-YOU",
    window_size=2,      # Words within 2 positions
)

# Access results
print(f"'{result.target}' appears {result.total_occurrences} times")

# Top collocates
for gloss, count in result.top_collocates(10):
    print(f"  {gloss}: {count}")

# Compute PMI (Pointwise Mutual Information)
corpus_freq = result.get_corpus_frequencies()
total_tokens = sum(corpus_freq.values())

for gloss in result.collocates:
    pmi = result.pmi(gloss, corpus_freq, total_tokens)
    print(f"  {gloss}: PMI={pmi:.3f}")
```

### N-gram Extraction

Extract frequently occurring sequences:

```python
from vltk.analysis import extract_ngrams

# Extract bigrams
bigrams = extract_ngrams(
    segments_by_file,
    n=2,
    min_frequency=5,
)

print("Top bigrams:")
for ngram, count in bigrams[:10]:
    print(f"  {' '.join(ngram)}: {count}")

# Extract trigrams
trigrams = extract_ngrams(segments_by_file, n=3, min_frequency=3)
```

### Lexical Statistics

Compute vocabulary statistics:

```python
from vltk.analysis import lexical_statistics

stats = lexical_statistics(segments_by_file)

print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Total tokens: {stats.total_tokens}")
print(f"Type-token ratio: {stats.type_token_ratio:.3f}")
print(f"Hapax legomena: {stats.hapax_legomena} ({stats.hapax_ratio:.1%})")

# Most common glosses
print("\nMost common:")
for gloss, count in stats.most_common[:10]:
    print(f"  {gloss}: {count}")

# Least common glosses
print("\nLeast common:")
for gloss, count in stats.least_common[:10]:
    print(f"  {gloss}: {count}")
```

---

## Clustering

Cluster poses or embeddings.

### Pose Clustering

```python
from vltk.analysis import PoseClusterer

# Initialize clusterer
clusterer = PoseClusterer(
    method="kmeans",      # "kmeans", "agglomerative", "hdbscan"
    n_clusters=10,        # For kmeans/agglomerative
    min_cluster_size=5,   # For hdbscan
)

# Fit on pose data
clusterer.fit(poses)  # PoseSequence or numpy array

# Get cluster assignments
labels = clusterer.predict(poses)

# Cluster statistics
sizes = clusterer.cluster_sizes()
centers = clusterer.get_cluster_centers()
```

### Embedding Clustering

```python
from vltk.analysis import cluster_embeddings, reduce_dimensions

# Cluster embeddings
result = cluster_embeddings(
    embeddings,           # (N, D) array
    sample_ids,           # List of sample identifiers
    method="hdbscan",
    min_cluster_size=5,
)

# Access results
print(f"Found {result.n_clusters} clusters")
print(f"Noise points: {result.n_noise}")

for cluster_id in range(result.n_clusters):
    samples = result.get_cluster_samples(cluster_id)
    print(f"Cluster {cluster_id}: {len(samples)} samples")

# Reduce dimensions for visualization
reduced = reduce_dimensions(
    embeddings,
    n_components=2,       # 2 or 3 for visualization
    method="umap",        # "umap", "tsne", "pca"
)
```

---

## Dataset Analysis

Compare and analyze datasets.

### Vocabulary Analysis

```python
from vltk.analysis import analyze_vocabulary

# Analyze single dataset
stats = analyze_vocabulary(dataset)

print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Total tokens: {stats.total_tokens}")
print(f"Samples with glosses: {stats.samples_with_glosses}")

# Vocabulary growth curve
growth = stats.vocabulary_growth
for point in growth:
    print(f"Samples: {point['samples']}, Vocab: {point['vocabulary']}")
```

### Duration Analysis

```python
from vltk.analysis import analyze_duration_patterns

# Get duration statistics per gloss
result = analyze_duration_patterns(segments_by_file, gloss="HELLO")

print(f"Mean duration: {result.mean:.3f}s")
print(f"Std deviation: {result.std:.3f}s")
print(f"Min: {result.min:.3f}s, Max: {result.max:.3f}s")
```

### Signer Analysis

```python
from vltk.analysis import analyze_signer_variation

# Analyze variation across signers
result = analyze_signer_variation(
    segments_by_file,
    signer_ids=signer_ids,
)

for signer, stats in result.items():
    print(f"{signer}: {stats['vocabulary_size']} glosses")
```

---

## Caption Analysis

Analyze subtitle/caption data.

```python
from vltk.analysis import analyze_caption_corpus

# Analyze captions
result = analyze_caption_corpus(
    captions,             # List of caption strings
    stopwords={"the", "a", "is"},
)

# Word frequencies
print("Top words:")
for word, count in result.word_frequencies[:20]:
    print(f"  {word}: {count}")

# Caption statistics
print(f"Total captions: {result.num_captions}")
print(f"Vocabulary size: {result.vocabulary_size}")
print(f"Average length: {result.avg_caption_length:.1f} words")
```
