# Dataset Overview

VLT supports loading 10+ sign language datasets with a unified API. Each dataset loader handles the specific file structure and annotation format, providing a consistent `Sample` interface.

## Quick Start

```python
from vlt.data.datasets import get_dataset, list_datasets

# See all available datasets
print(list_datasets())
# ['asl_citizen', 'asldict', 'bobsl', 'bslcp', 'csl_daily', 'how2sign', ...]

# Load a dataset
dataset = get_dataset("wlasl", root="/data/datasets/singlevideo/wlasl", split="train")
print(f"Loaded {len(dataset)} samples")

# Access a sample
sample = dataset[0]
print(f"Sample ID: {sample.id}")
print(f"Glosses: {sample.glosses}")
print(f"Video: {sample.video_path}")
```

**Expected output:**
```
['asl_citizen', 'asldict', 'bobsl', 'bslcp', 'csl_daily', 'how2sign', 'phoenix2014t', 'wlasl', 'yt_asl', 'ytsl25']
Loaded 14289 samples
Sample ID: wlasl_00001
Glosses: ['book']
Video: /data/datasets/singlevideo/wlasl/videos/00001.mp4
```

## Supported Datasets

### American Sign Language (ASL)

| Dataset | Type | Annotations | Videos | Classes | Notes |
|---------|------|-------------|--------|---------|-------|
| **WLASL** | Isolated | Gloss labels | ~21,000 | 2000 | Most common benchmark for isolated ASL recognition |
| **ASL-Citizen** | Isolated | Gloss labels | ~84,000 | 2731 | Community-sourced with diverse signers |
| **How2Sign** | Continuous | Translations, glosses | ~35,000 | - | Instructional content with aligned text |
| **YT-ASL** | Continuous | Auto-captions | Large | - | YouTube-sourced, noisy labels |
| **ASLDict** | Isolated | Glosses | ~3,000 | ~3000 | Dictionary-style single signs |

### British Sign Language (BSL)

| Dataset | Type | Annotations | Videos | Notes |
|---------|------|-------------|--------|-------|
| **BSLCP** | Continuous | ELAN glosses | ~1,000 | Multi-view corpus with detailed linguistic annotations |
| **BOBSL** | Continuous | Mouthings, subtitles | ~1,400 hrs | BBC archive with automatic mouthings |

### German Sign Language (DGS)

| Dataset | Type | Annotations | Videos | Notes |
|---------|------|-------------|--------|-------|
| **Phoenix-2014T** | Continuous | Glosses + translations | ~8,200 | Weather broadcast domain, standard SLT benchmark |

### Chinese Sign Language (CSL)

| Dataset | Type | Annotations | Videos | Notes |
|---------|------|-------------|--------|-------|
| **CSL-Daily** | Continuous | Translations | ~21,000 | Daily conversation scenarios |

### Multilingual

| Dataset | Languages | Type | Videos | Notes |
|---------|-----------|------|--------|-------|
| **YTSL-25** | 25 sign languages | Continuous | Large | YouTube-sourced multilingual corpus |

## Unified API

All datasets share the same interface:

```python
from vlt.data.datasets import get_dataset

# Load any dataset
dataset = get_dataset("wlasl", root="/path/to/data", split="train")

# Iterate over samples
for sample in dataset:
    print(f"ID: {sample.id}")
    print(f"Glosses: {sample.glosses}")
    print(f"Video: {sample.video_path}")
```

## Sample Structure

Every sample provides:

```python
sample.id           # Unique identifier
sample.video_path   # Path to video file
sample.poses        # Pose data (if loaded)
sample.segments     # Timed annotation segments
sample.glosses      # List of gloss labels
sample.text         # Sentence-level translation (if available)
sample.signer_id    # Signer identifier (if available)
sample.dataset      # Dataset name
sample.split        # Data split (train/val/test)
sample.metadata     # Additional metadata dict
```

## Loading with Features

```python
# Load with pre-extracted poses
dataset = get_dataset(
    "bslcp",
    root="/path/to/bslcp",
    feature_root="/path/to/features",
    load_poses=True,
    pose_format="wilor",
)

sample = dataset[0]
if sample.poses is not None:
    print(f"Pose shape: {sample.poses.shape}")
```

## Filtering and Selection

Every dataset supports `len()`, indexing, iteration, `sample_ids` and
`get_by_id()`. Vocabulary and signer helpers are defined per dataset, and the
filtering helpers return **sample IDs**; pass them to `get_by_id()` to load the
samples:

```python
# Vocabulary (a list of gloss strings)
vocab = dataset.get_vocabulary()

# WLASL: all sample IDs for one gloss
ids = dataset.get_class_samples("book")
samples = [dataset.get_by_id(i) for i in ids]
```

| Helper | Datasets |
|--------|----------|
| `get_vocabulary()` | WLASL, ASL-Citizen, ASLDict, BSLCP, BOBSL, Phoenix-2014T, CSL-Daily |
| `get_signers()` | ASL-Citizen, How2Sign, BSLCP, Phoenix-2014T |
| `get_samples_by_signer(signer_id)` | ASL-Citizen, How2Sign |
| `get_signer_samples(signer_id)` | WLASL |
| `filter_by_signer(signer)` | BSLCP |
| `get_class_samples(gloss)` | WLASL |
| `filter_by_word(word)` / `filter_by_source(source)` | ASLDict |

## Dataset-Specific Loading

Each dataset has specific parameters. Here are common configurations:

### WLASL

```python
dataset = get_dataset(
    "wlasl",
    root="/data/datasets/singlevideo/wlasl",
    split="train",           # train, val, test
    num_classes=100,         # 100, 300, 1000, or 2000
)
```

### BSLCP (Multi-view)

```python
dataset = get_dataset(
    "bslcp",
    root="/data/datasets/multiview/bslcp",
    split="all",             # BSLCP has no official splits
    signer_filter=["BF", "BM"],  # optional: only these signers
)
```

### Phoenix-2014T

```python
dataset = get_dataset(
    "phoenix2014t",
    root="/data/datasets/singlevideo/phoenix2014t",
    split="train",           # train, dev/val, test
    use_text=True,           # include German translations in sample.text
)
```

### How2Sign

```python
dataset = get_dataset(
    "how2sign",
    root="/data/datasets/singlevideo/how2sign",
    split="train",
    view="front",            # camera view: front (default) or side
)
```

## Loading with Pre-extracted Features

For faster loading, use pre-extracted pose features:

```python
dataset = get_dataset(
    "bslcp",
    root="/data/datasets/multiview/bslcp",
    feature_root="/data/SignFeaturePool/features2/bslcp/wilor",
    load_poses=True,
    pose_format="wilor",
)

sample = dataset[0]
if sample.poses is not None:
    print(f"Pose shape: {sample.poses.shape}")  # (T, N, C) - frames, keypoints, coords
```

## Statistics and Exploration

```python
from collections import Counter

print(f"Total samples: {len(dataset)}")
print(f"Vocabulary size: {len(dataset.get_vocabulary())}")

# Gloss frequencies
counts = Counter(g for s in dataset for g in (s.glosses or []))
print(f"Top 10 glosses: {counts.most_common(10)}")

# Duration distribution (None when a sample has neither poses nor segments)
durations = [s.duration for s in dataset if s.duration is not None]
print(f"Mean duration: {sum(durations)/len(durations):.2f}s")
```

**Expected output:**
```
Total samples: 14289
Vocabulary size: 2000
Top 10 glosses: [('book', 45), ('drink', 42), ('computer', 41), ...]
Mean duration: 2.34s
```
