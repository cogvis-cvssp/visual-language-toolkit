# Dataset Overview

VLTK supports loading 10+ sign language datasets with a unified API. Each dataset loader handles the specific file structure and annotation format, providing a consistent `Sample` interface.

## Quick Start

```python
from vltk.data.datasets import get_dataset, list_datasets

# See all available datasets
print(list_datasets())
# ['wlasl', 'asl_citizen', 'how2sign', 'bslcp', 'bobsl', 'phoenix', 'csl_daily', ...]

# Load a dataset
dataset = get_dataset("wlasl", root="/vol/research/datasets/singlevideo/wlasl", split="train")
print(f"Loaded {len(dataset)} samples")

# Access a sample
sample = dataset[0]
print(f"Sample ID: {sample.id}")
print(f"Glosses: {sample.glosses}")
print(f"Video: {sample.video_path}")
```

**Expected output:**
```
['wlasl', 'asl_citizen', 'how2sign', 'bslcp', 'bobsl', 'phoenix', 'csl_daily', 'ytsl', 'asldict']
Loaded 14289 samples
Sample ID: wlasl_00001
Glosses: ['BOOK']
Video: /vol/research/datasets/singlevideo/wlasl/videos/00001.mp4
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
from vltk.data.datasets import get_dataset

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
sample.translation  # Text translation (if available)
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

```python
# Get vocabulary
vocab = dataset.get_vocabulary()

# Get specific samples
samples = dataset.get_samples_by_gloss("HELLO")

# Filter by signer
signers = dataset.get_signers()
signer_samples = dataset.filter_by_signer(signers[0])
```

## Dataset-Specific Loading

Each dataset has specific parameters. Here are common configurations:

### WLASL

```python
dataset = get_dataset(
    "wlasl",
    root="/vol/research/datasets/singlevideo/wlasl",
    split="train",           # train, val, test
    num_classes=100,         # 100, 300, 1000, or 2000
)
```

### BSLCP (Multi-view)

```python
dataset = get_dataset(
    "bslcp",
    root="/vol/research/datasets/multiview/bslcp",
    split="train",
    camera="front",          # front, side, or all
)
```

### Phoenix-2014T

```python
dataset = get_dataset(
    "phoenix",
    root="/vol/research/datasets/singlevideo/phoenix2014t",
    split="train",
    include_translation=True,  # Include German translations
)
```

### How2Sign

```python
dataset = get_dataset(
    "how2sign",
    root="/vol/research/datasets/singlevideo/how2sign",
    split="train",
    view="frontal",          # frontal, side
)
```

## Loading with Pre-extracted Features

For faster loading, use pre-extracted pose features:

```python
dataset = get_dataset(
    "bslcp",
    root="/vol/research/datasets/multiview/bslcp",
    feature_root="/vol/research/SignFeaturePool/features2/bslcp/wilor",
    load_poses=True,
    pose_format="wilor",
)

sample = dataset[0]
if sample.poses is not None:
    print(f"Pose shape: {sample.poses.shape}")  # (T, N, C) - frames, keypoints, coords
```

## Statistics and Exploration

```python
# Dataset statistics
stats = dataset.get_statistics()
print(f"Total samples: {stats['total_samples']}")
print(f"Vocabulary size: {stats['vocabulary_size']}")
print(f"Unique signers: {stats['num_signers']}")

# Vocabulary
vocab = dataset.get_vocabulary()
print(f"Top 10 glosses: {vocab.most_common(10)}")

# Duration distribution
durations = [s.duration for s in dataset]
print(f"Mean duration: {sum(durations)/len(durations):.2f}s")
```

**Expected output:**
```
Total samples: 14289
Vocabulary size: 2000
Unique signers: 119
Top 10 glosses: [('BOOK', 45), ('DRINK', 42), ('COMPUTER', 41), ...]
Mean duration: 2.34s
```
