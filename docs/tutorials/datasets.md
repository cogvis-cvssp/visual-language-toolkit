# Working with Datasets

This tutorial covers loading and analyzing sign language datasets with SLTK.

## Supported Datasets

SLTK provides loaders for common sign language datasets:

| Dataset | Languages | Tasks |
|---------|-----------|-------|
| WLASL | ASL | Isolated SLR |
| ASL Citizen | ASL | Isolated SLR |
| How2Sign | ASL | Continuous SLR, Translation |
| PHOENIX-14T | DGS | Continuous SLR, Translation |
| BOBSL | BSL | Continuous SLR |
| BSLCP | BSL | Continuous SLR |
| CSL-Daily | CSL | Translation |

## Loading a Dataset

### Basic Loading

```python
from sltk.data.datasets import WLASLDataset

# Load training split
dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",
    num_classes=100,  # WLASL100, WLASL300, WLASL1000, WLASL2000
)

print(f"Loaded {len(dataset)} samples")
print(f"Vocabulary: {len(dataset.get_vocabulary())} signs")

# Access a sample
sample = dataset[0]
print(f"Sample ID: {sample.id}")
print(f"Glosses: {sample.glosses}")
print(f"Video path: {sample.video_path}")
```

### Available Splits

```python
train = WLASLDataset(root="/path/to/wlasl", split="train")
val = WLASLDataset(root="/path/to/wlasl", split="val")
test = WLASLDataset(root="/path/to/wlasl", split="test")
```

### Using the Dataset Registry

```python
from sltk.data.datasets import get_dataset, list_datasets

# List available datasets
print(list_datasets())
# ['asl_citizen', 'bslcp', 'bobsl', 'csl_daily', 'how2sign', 'phoenix', 'wlasl', ...]

# Load by name
dataset = get_dataset("wlasl", root="/path/to/wlasl", split="train")
```

## Sample Structure

Each sample is a `Sample` dataclass:

```python
sample = dataset[0]

# Identifiers
sample.id           # str — unique sample ID
sample.dataset      # str — dataset name

# Media
sample.video_path   # Path | None — path to video file
sample.poses        # PoseSequence | None — loaded pose data

# Annotations
sample.glosses      # list[str] | None — gloss labels
sample.segments     # SegmentList | None — timed segments
sample.text         # str | None — sentence translation

# Metadata
sample.signer_id    # str | None — signer identifier
sample.split        # str | None — data split (train/val/test)
sample.metadata     # dict — additional information
```

## Iterating Over Dataset

### Simple Iteration

```python
for sample in dataset:
    print(f"{sample.id}: {sample.glosses}")
```

### With Progress Bar

```python
from tqdm import tqdm

for sample in tqdm(dataset, desc="Processing"):
    if sample.video_path and sample.video_path.exists():
        pass  # Process sample
```

### DataLoader Integration

```python
from torch.utils.data import DataLoader

def collate_fn(samples):
    return {
        "ids": [s.id for s in samples],
        "glosses": [s.glosses for s in samples],
        "video_paths": [s.video_path for s in samples],
    }

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=4,
)

for batch in loader:
    print(f"Batch of {len(batch['ids'])} samples")
```

## Filtering Samples

### By Gloss

```python
hello_samples = [s for s in dataset if "HELLO" in (s.glosses or [])]
print(f"Found {len(hello_samples)} samples with HELLO")
```

### By Signer

```python
from collections import defaultdict

by_signer = defaultdict(list)
for sample in dataset:
    if sample.signer_id:
        by_signer[sample.signer_id].append(sample)

print(f"Found {len(by_signer)} signers")
for signer, samples in list(by_signer.items())[:5]:
    print(f"  {signer}: {len(samples)} samples")
```

## Dataset Summary

```python
summary = dataset.summary()

print(f"Name: {summary['name']}")
print(f"Split: {summary['split']}")
print(f"Samples: {summary['num_samples']}")
print(f"Tasks: {summary['tasks']}")
print(f"Languages: {summary['languages']}")
```

## Loading with Pre-Extracted Poses

```python
# Load with pre-extracted feature files
dataset = WLASLDataset(
    root="/path/to/wlasl",
    feature_root="/path/to/features",  # Directory with H5 files
    load_poses=True,
    pose_format="wilor",
    split="train",
)

sample = dataset[0]
if sample.poses is not None:
    print(f"Frames: {sample.poses.num_frames}")
    print(f"Format: {sample.poses.format}")
    print(f"Duration: {sample.poses.duration:.2f}s")
```

### Manual Pose Loading

```python
from sltk.io import load_poses_h5
from pathlib import Path

pose_root = Path("/path/to/poses")
for sample in dataset:
    pose_path = pose_root / f"{sample.id}_wilor.h5"
    if pose_path.exists():
        sample.poses = load_poses_h5(pose_path)
```

## Vocabulary Analysis

```python
from sltk.analysis import lexical_statistics

# Build segments dict from dataset
segments_by_file = {}
for sample in dataset:
    if sample.segments:
        segments_by_file[sample.id] = list(sample.segments)

stats = lexical_statistics(segments_by_file)

print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Total tokens: {stats.total_tokens}")
print(f"Type-token ratio: {stats.type_token_ratio:.3f}")

print("\nTop 10 glosses:")
for gloss, count in stats.top_glosses(10):
    print(f"  {gloss}: {count}")
```

## Exporting Dataset

### Export to CSV

```python
import csv

with open("dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "video_path", "glosses", "signer_id"])

    for sample in dataset:
        writer.writerow([
            sample.id,
            str(sample.video_path) if sample.video_path else "",
            " ".join(sample.glosses) if sample.glosses else "",
            sample.signer_id or "",
        ])
```

### Export Vocabulary

```python
vocab = dataset.get_vocabulary()
print(f"Vocabulary size: {len(vocab)}")
print(f"First 10: {vocab[:10]}")
```

## Next Steps

- [Pose Extraction](extraction.md) — Extract poses from dataset videos
- [Concordance](concordance.md) — Build concordances from annotations
- [Full Pipeline](full_pipeline.md) — End-to-end processing workflow
