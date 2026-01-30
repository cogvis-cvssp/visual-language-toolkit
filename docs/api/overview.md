# API Reference

Complete API reference for the Visual Language Toolkit (VLTK).

## Architecture Overview

VLTK is organized into modules that can be used independently or chained together:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA SOURCES                                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   Videos    │  │  Datasets   │  │ ELAN Files  │  │  H5 Poses   │        │
│  │  (.mp4)     │  │  (WLASL,    │  │   (.eaf)    │  │   (.h5)     │        │
│  │             │  │   BSLCP...) │  │             │  │             │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              EXTRACTION / I/O                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ MediaPipe   │  │   Dataset   │  │  read_eaf() │  │ load_h5()   │        │
│  │ WiLoR       │  │   Loaders   │  │ write_eaf() │  │ save_h5()   │        │
│  │ NLF         │  │             │  │             │  │             │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CORE DATA STRUCTURES                               │
│           ┌──────────────────────────────────────────────────┐              │
│           │  PoseSequence (T, N, C)  │  Segment  │  Sample   │              │
│           └──────────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              PROCESSING                                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ Normalize   │  │  Resample   │  │   Smooth    │  │  Features   │        │
│  │ (shoulder,  │  │  (fps, len) │  │ (gaussian,  │  │  (angles,   │        │
│  │  hip, wrist)│  │             │  │  savgol)    │  │   velocity) │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          ANALYSIS & TASKS                                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ Linguistic  │  │ Embedding   │  │ Segmenta-   │  │  Metrics    │        │
│  │ (KWIC,      │  │ (SignRep,   │  │   tion      │  │ (BLEU, IoU) │        │
│  │  n-grams)   │  │  similarity)│  │             │  │             │        │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Common Workflows

| Task | Modules Used | Description |
|------|--------------|-------------|
| **Dataset exploration** | `data.datasets` → `analysis.linguistic` | Load dataset, compute vocabulary stats, build concordances |
| **Feature extraction** | `extraction` → `processing` → `io.h5` | Extract poses from video, normalize, save to H5 |
| **Sign segmentation** | `io.h5` → `segmentation` → `io.elan` | Load poses, detect boundaries, export to ELAN |
| **Similarity search** | `extraction` → `embedding` | Embed videos, find similar signs across datasets |
| **Model evaluation** | `data.datasets` → `metrics` | Load predictions and references, compute BLEU/WER |

## Module Overview

### Core Data

| Module | Description |
|--------|-------------|
| [`vltk.data.core`](data.md#core-data-structures) | Core data structures (PoseSequence, Segment, Sample) |
| [`vltk.data.datasets`](data.md#datasets) | Dataset loaders for 10+ sign language datasets |
| [`vltk.data.formats`](data.md#formats) | Pose format converters (MediaPipe, WiLoR, SMPLX) |

### Pose Extraction

| Module | Description |
|--------|-------------|
| [`vltk.extraction.mediapipe`](extraction.md#mediapipe) | MediaPipe holistic (body, hands, face) |
| [`vltk.extraction.wilor`](extraction.md#wilor) | WiLoR 3D hand mesh with MANO parameters |
| [`vltk.extraction.nlf`](extraction.md#nlf) | Neural Lifting Field SMPLX extraction |
| [`vltk.extraction.uplift`](extraction.md#uplift) | 2D to 3D pose lifting |

### Analysis

| Module | Description |
|--------|-------------|
| [`vltk.analysis.linguistic`](analysis.md#linguistic-analysis) | Concordance, n-grams, co-occurrence |
| [`vltk.analysis.clustering`](analysis.md#clustering) | Pose clustering (K-means, HDBSCAN) |
| [`vltk.analysis.datasets`](analysis.md#dataset-analysis) | Dataset statistics and comparison |
| [`vltk.analysis.captions`](analysis.md#caption-analysis) | Caption/subtitle analysis |

### Embedding & Similarity

| Module | Description |
|--------|-------------|
| [`vltk.embedding.signrep`](embedding.md#signrep) | SignRep video embeddings |
| [`vltk.embedding.similarity`](embedding.md#similarity-search) | Cross-dataset similarity search |

### Processing

| Module | Description |
|--------|-------------|
| [`vltk.processing.normalization`](processing.md#normalization) | Pose normalization methods |
| [`vltk.processing.features`](processing.md#features) | Feature extraction (angles, HaMeR) |

### I/O

| Module | Description |
|--------|-------------|
| [`vltk.io.elan`](io.md#elan) | ELAN (.eaf) file reading and writing |
| [`vltk.io.h5`](io.md#hdf5) | HDF5 pose file handling |

### Segmentation

| Module | Description |
|--------|-------------|
| [`vltk.segmentation`](segmentation.md) | Automatic sign segmentation |

### Metrics

| Module | Description |
|--------|-------------|
| [`vltk.metrics.segmentation`](metrics.md#segmentation) | Segmentation evaluation (IoU, F1) |
| [`vltk.metrics.translation`](metrics.md#translation) | Translation metrics (BLEU, WER) |

### Visualization

| Module | Description |
|--------|-------------|
| [`vltk.visualisation.poses`](visualisation.md#poses) | Pose visualization |
| [`vltk.visualisation.segments`](visualisation.md#segments) | Timeline visualization |

### Utilities

| Module | Description |
|--------|-------------|
| [`vltk.utils.research`](utils.md) | Batch processing, export utilities |
| [`vltk.cli`](cli.md) | Command line interface |
| [`vltk.api`](rest-api.md) | REST API server |

---

## Quick Import Guide

```python
# Core data structures
from vltk.data import PoseSequence, Segment, SegmentList, Sample

# Dataset loading
from vltk.data.datasets import get_dataset, list_datasets, WLASLDataset

# Pose extraction
from vltk.extraction import MediaPipeExtractor, WiLoRExtractor

# Analysis
from vltk.analysis import build_concordance, analyze_cooccurrence, lexical_statistics

# Embedding
from vltk.embedding import SignRepEmbedder, SimilaritySearch

# I/O
from vltk.io import read_eaf, write_eaf, load_poses_h5, save_poses_h5

# Processing
from vltk.processing import normalize, resample

# Segmentation
from vltk.segmentation import SignSegmenter, segment_video

# Metrics
from vltk.metrics import segment_iou, compute_wer

# Visualization
from vltk.visualisation import plot_poses, plot_timeline
```

---

## Common Patterns

### Loading a Dataset

```python
from vltk.data.datasets import get_dataset, list_datasets

# List available datasets
print(list_datasets())
# ['wlasl', 'asl_citizen', 'bslcp', 'bobsl', 'how2sign', ...]

# Load a dataset
dataset = get_dataset("wlasl", root="/path/to/wlasl", split="train")

# Access samples
for sample in dataset:
    print(f"{sample.id}: {sample.glosses}")
```

### Extracting Poses

```python
from vltk.extraction import MediaPipeExtractor

# Initialize and load model
extractor = MediaPipeExtractor()
extractor.load_model()

# Extract from video
result = extractor.extract_from_video("video.mp4")
poses = result.poses  # PoseSequence

# Save poses
poses.save("output.h5")
```

### Running Linguistic Analysis

```python
from vltk.analysis import build_concordance, lexical_statistics
from vltk.io import read_eaf

# Load annotations
segments_by_file = {}
for eaf_file in eaf_files:
    segments_by_file[eaf_file.stem] = list(read_eaf(eaf_file))

# Build concordance
concordance = build_concordance(segments_by_file, "HELLO", context_window=3)

# Get vocabulary statistics
stats = lexical_statistics(segments_by_file)
print(f"Vocabulary: {stats.vocabulary_size} types, {stats.total_tokens} tokens")
```

### Similarity Search

```python
from vltk.embedding import SignRepEmbedder, SimilaritySearch

# Initialize
embedder = SignRepEmbedder()
search = SimilaritySearch(embedder)

# Index a dataset
search.index_dataset(dataset)

# Find similar signs
matches = search.find_similar("query.mp4", top_k=10)
for match in matches:
    print(f"{match.sample_id}: {match.score:.3f}")
```

---

## REST API

Start the API server:

```bash
uvicorn vltk.api.main:app --port 8000
```

Access interactive documentation at `http://localhost:8000/docs`.

See [REST API Reference](rest-api.md) for endpoint details.

---

## Command Line Interface

```bash
# Convert formats
vltk convert input.npy output.h5 --from mediapipe --to h5

# Evaluate predictions
vltk evaluate predictions.eaf references.eaf --task segmentation

# File info
vltk info poses.h5

# ELAN conversion
vltk to-elan segments.json -o output.eaf
vltk from-elan annotations.eaf -o segments.json
```

See [CLI Reference](cli.md) for all commands
