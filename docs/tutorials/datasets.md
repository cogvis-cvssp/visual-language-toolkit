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
| YTSL | Various | Translation |

## Loading a Dataset

### Basic Loading

```python
from sltk.data.datasets import WLASLDataset

# Load training split
dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",
)

print(f"Loaded {len(dataset)} samples")
print(f"Vocabulary size: {dataset.vocabulary_size}")

# Access a sample
sample = dataset[0]
print(f"Sample ID: {sample.id}")
print(f"Glosses: {sample.glosses}")
print(f"Video path: {sample.video_path}")
```

### Available Splits

```python
# Load different splits
train = WLASLDataset(root="/path/to/wlasl", split="train")
val = WLASLDataset(root="/path/to/wlasl", split="val")
test = WLASLDataset(root="/path/to/wlasl", split="test")

# Load all data
all_data = WLASLDataset(root="/path/to/wlasl", split="all")
```

### Using Dataset Registry

```python
from sltk.data.datasets import get_dataset, list_datasets

# List available datasets
print(list_datasets())
# ['wlasl', 'asl_citizen', 'how2sign', 'phoenix', 'bobsl', ...]

# Load by name
dataset = get_dataset("wlasl", root="/path/to/wlasl", split="train")
```

## Sample Structure

Each sample contains:

```python
sample = dataset[0]

# Identifiers
sample.id           # Unique sample ID
sample.dataset      # Dataset name

# Media
sample.video_path   # Path to video file
sample.poses        # PoseSequence (if loaded)

# Annotations
sample.glosses      # List of gloss labels
sample.segments     # SegmentList with timing
sample.translation  # Text translation (if available)

# Metadata
sample.signer_id    # Signer identifier
sample.metadata     # Additional metadata dict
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
        # Process sample
        pass
```

### DataLoader Integration

```python
from torch.utils.data import DataLoader

def collate_fn(samples):
    """Custom collate for variable-length data."""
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
# Filter samples containing specific gloss
hello_samples = [s for s in dataset if "HELLO" in s.glosses]
print(f"Found {len(hello_samples)} samples with HELLO")
```

### By Signer

```python
# Group by signer
from collections import defaultdict

by_signer = defaultdict(list)
for sample in dataset:
    if sample.signer_id:
        by_signer[sample.signer_id].append(sample)

print(f"Found {len(by_signer)} signers")
for signer, samples in list(by_signer.items())[:5]:
    print(f"  {signer}: {len(samples)} samples")
```

### By Duration

```python
# Filter by video duration
short_samples = []
for sample in dataset:
    if sample.segments:
        duration = max(s.end for s in sample.segments)
        if duration < 3.0:  # Under 3 seconds
            short_samples.append(sample)
```

## Dataset Statistics

### Vocabulary Analysis

```python
from sltk.analysis import analyze_vocabulary

stats = analyze_vocabulary(dataset)

print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Total tokens: {stats.total_tokens}")
print(f"Type-token ratio: {stats.type_token_ratio:.3f}")

print("\nTop 10 glosses:")
for gloss, count in stats.most_common[:10]:
    print(f"  {gloss}: {count}")
```

### Duration Statistics

```python
from collections import Counter
import numpy as np

durations = []
for sample in dataset:
    if sample.segments:
        duration = max(s.end for s in sample.segments)
        durations.append(duration)

durations = np.array(durations)
print(f"Mean duration: {durations.mean():.2f}s")
print(f"Std duration: {durations.std():.2f}s")
print(f"Min: {durations.min():.2f}s, Max: {durations.max():.2f}s")
```

## Cross-Dataset Comparison

```python
from sltk.data.datasets import WLASLDataset, ASLCitizenDataset
from sltk.utils import compute_dataset_statistics, compare_vocabularies

# Load datasets
wlasl = WLASLDataset(root="/path/to/wlasl")
asl_citizen = ASLCitizenDataset(root="/path/to/asl_citizen")

# Get ELAN files
wlasl_files = [s.video_path.with_suffix(".eaf") for s in wlasl if s.video_path]
citizen_files = [s.video_path.with_suffix(".eaf") for s in asl_citizen if s.video_path]

# Compare vocabularies
stats1 = compute_dataset_statistics(wlasl_files, name="WLASL")
stats2 = compute_dataset_statistics(citizen_files, name="ASL Citizen")

comparison = compare_vocabularies(stats1, stats2)

print(f"Shared vocabulary: {comparison['shared_count']} glosses")
print(f"Overlap ratio: {comparison['overlap_ratio']:.1%}")
```

## Loading with Poses

### Automatic Pose Loading

```python
# Load with pre-extracted poses
dataset = WLASLDataset(
    root="/path/to/wlasl",
    pose_root="/path/to/poses",  # Directory with H5 files
    split="train",
)

sample = dataset[0]
if sample.poses is not None:
    print(f"Poses: {sample.poses.num_frames} frames")
    print(f"Format: {sample.poses.format}")
```

### Manual Pose Loading

```python
from sltk.io import load_poses_h5

for sample in dataset:
    pose_path = pose_root / f"{sample.id}_mediapipe.h5"

    if pose_path.exists():
        sample.poses = load_poses_h5(pose_path)
```

## Creating Custom Splits

```python
import random
from sltk.data.datasets import WLASLDataset

# Load full dataset
dataset = WLASLDataset(root="/path/to/wlasl", split="all")

# Shuffle sample IDs
sample_ids = list(dataset._index)
random.shuffle(sample_ids)

# Split 80/10/10
n = len(sample_ids)
train_ids = set(sample_ids[:int(0.8*n)])
val_ids = set(sample_ids[int(0.8*n):int(0.9*n)])
test_ids = set(sample_ids[int(0.9*n):])

# Create splits
train_samples = [s for s in dataset if s.id in train_ids]
val_samples = [s for s in dataset if s.id in val_ids]
test_samples = [s for s in dataset if s.id in test_ids]

print(f"Train: {len(train_samples)}")
print(f"Val: {len(val_samples)}")
print(f"Test: {len(test_samples)}")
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
from collections import Counter
import json

# Count glosses
gloss_counts = Counter()
for sample in dataset:
    if sample.glosses:
        gloss_counts.update(sample.glosses)

# Save vocabulary
vocab = {
    "glosses": list(gloss_counts.keys()),
    "counts": dict(gloss_counts.most_common()),
    "size": len(gloss_counts),
}

with open("vocabulary.json", "w") as f:
    json.dump(vocab, f, indent=2)
```

## Best Practices

1. **Check data availability**: Verify video files exist before processing
2. **Handle missing data**: Some samples may lack annotations or poses
3. **Use batch processing**: Process samples in batches for efficiency
4. **Cache results**: Save intermediate results to avoid recomputation

```python
# Example: Robust processing loop
from pathlib import Path

output_dir = Path("processed/")
output_dir.mkdir(exist_ok=True)

for sample in dataset:
    output_file = output_dir / f"{sample.id}.json"

    # Skip if already processed
    if output_file.exists():
        continue

    # Skip if video missing
    if not sample.video_path or not sample.video_path.exists():
        print(f"Skipping {sample.id}: video not found")
        continue

    # Process and save
    try:
        result = process_sample(sample)
        with open(output_file, "w") as f:
            json.dump(result, f)
    except Exception as e:
        print(f"Error processing {sample.id}: {e}")
```

## Next Steps

After loading datasets:

1. **Extract poses**: Run pose extraction on videos
2. **Linguistic analysis**: Analyze vocabulary and patterns
3. **Model training**: Use samples for training
