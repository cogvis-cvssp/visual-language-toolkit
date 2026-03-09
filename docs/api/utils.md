# Utils Module

Research utilities for dataset analysis, batch processing, and ML workflows.

## Overview

The utils module provides tools for:

| Function | Description |
|----------|-------------|
| `compute_dataset_statistics` | Analyze dataset vocabulary and segments |
| `compare_vocabularies` | Compare two datasets |
| `find_gloss_examples` | Search for gloss occurrences |
| `export_segments_for_training` | Export data for ML training |
| `create_vocabulary_mapping` | Build gloss-to-ID mappings |
| `batch_extract_poses` | Batch pose extraction |
| `compute_pose_coverage` | Analyze pose detection quality |
| `align_poses_to_segments` | Align poses with annotations |

---

## Dataset Statistics

### Compute Statistics

```python
from sltk.utils import compute_dataset_statistics
from pathlib import Path

elan_files = list(Path("annotations/").glob("*.eaf"))

stats = compute_dataset_statistics(elan_files)

print(f"Total files: {stats.num_files}")
print(f"Total segments: {stats.total_segments}")
print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Total duration: {stats.total_duration:.1f}s")
print(f"Type-token ratio: {stats.type_token_ratio:.3f}")
```

### Compare Datasets

```python
from sltk.utils import compute_dataset_statistics, compare_vocabularies

stats1 = compute_dataset_statistics(dataset1_files, name="BSLCP")
stats2 = compute_dataset_statistics(dataset2_files, name="BOBSL")

comparison = compare_vocabularies(stats1, stats2)

print(f"Shared vocabulary: {comparison['shared_count']} glosses")
print(f"Overlap ratio: {comparison['overlap_ratio']:.1%}")
print(f"Only in {stats1.name}: {comparison['only_in_first']}")
print(f"Only in {stats2.name}: {comparison['only_in_second']}")
```

---

## Finding Examples

### Search for Glosses

```python
from sltk.utils import find_gloss_examples

examples = find_gloss_examples(
    gloss="HELLO",
    elan_files=elan_files,
    max_examples=20,
    context_window=2,  # Surrounding glosses
)

for ex in examples:
    print(f"File: {ex['file']}")
    print(f"Time: {ex['start']:.2f}s - {ex['end']:.2f}s")
    print(f"Context: {' '.join(ex['context'])}")
    print()
```

---

## Training Data Export

### Export Segments for Training

```python
from sltk.utils import export_segments_for_training

output_path = export_segments_for_training(
    elan_files=elan_files,
    output_path="training_data.csv",
    format="csv",           # "csv", "json", or "jsonl"
    include_context=True,   # Include surrounding glosses
    context_window=2,
)

print(f"Exported to {output_path}")
```

Output format (CSV):
```csv
file,start,end,duration,label,context_left,context_right
video1,0.0,1.5,1.5,HELLO,START,WORLD
video1,1.5,3.0,1.5,WORLD,HELLO,HOW
```

### Create Vocabulary Mapping

```python
from sltk.utils import create_vocabulary_mapping

mapping = create_vocabulary_mapping(
    elan_files=elan_files,
    min_frequency=5,        # Minimum occurrences
    special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
)

print(f"Vocabulary size: {len(mapping['gloss_to_id'])}")
print(f"Special tokens: {mapping['special_tokens']}")

# Save for training
import json
with open("vocab.json", "w") as f:
    json.dump(mapping, f)
```

---

## Pose Processing

### Batch Extraction

```python
from sltk.utils import batch_extract_poses
from pathlib import Path

video_dir = Path("videos/")
output_dir = Path("poses/")

results = batch_extract_poses(
    video_dir=video_dir,
    output_dir=output_dir,
    extractor="mediapipe",  # or "wilor"
    skip_existing=True,
    show_progress=True,
)

print(f"Processed: {results['successful']}")
print(f"Failed: {results['failed']}")
```

### Compute Pose Coverage

Analyze detection quality:

```python
from sltk.utils import compute_pose_coverage

coverage = compute_pose_coverage("poses/video.h5")

print(f"Total frames: {coverage['total_frames']}")
print(f"Detected frames: {coverage['detected_frames']}")
print(f"Coverage: {coverage['coverage_pct']:.1f}%")
print(f"Gaps: {coverage['num_gaps']}")
print(f"Max gap: {coverage['max_gap_frames']} frames")
```

### Align Poses to Segments

```python
from sltk.utils import align_poses_to_segments
from sltk.io import load_poses_h5, read_eaf

poses = load_poses_h5("video.h5")
segments = read_eaf("annotations.eaf")

aligned = align_poses_to_segments(
    poses=poses,
    segments=segments,
    padding_frames=2,  # Extra frames around each segment
)

for seg_id, seg_poses in aligned.items():
    print(f"Segment {seg_id}: {seg_poses.num_frames} frames")
```

---

## DatasetStats Class

The `DatasetStats` class holds comprehensive statistics:

```python
from sltk.utils import DatasetStats

stats = DatasetStats(
    name="MyDataset",
    elan_files=elan_files,
)

# Access statistics
stats.num_files           # Number of files
stats.total_segments      # Total segment count
stats.vocabulary_size     # Unique glosses
stats.total_duration      # Total duration (seconds)
stats.type_token_ratio    # Vocabulary diversity
stats.frequencies         # Gloss frequency dict
stats.most_common         # Top N glosses
stats.hapax_legomena      # Glosses appearing once

# Export to dict
data = stats.to_dict()
```

---

## Common Patterns

### Prepare Training Split

```python
from sltk.utils import compute_dataset_statistics, export_segments_for_training
from pathlib import Path
import random

all_files = list(Path("annotations/").glob("*.eaf"))
random.shuffle(all_files)

# Split 80/10/10
n = len(all_files)
train_files = all_files[:int(0.8*n)]
val_files = all_files[int(0.8*n):int(0.9*n)]
test_files = all_files[int(0.9*n):]

# Export each split
for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
    export_segments_for_training(
        elan_files=files,
        output_path=f"data/{split_name}.csv",
    )

    stats = compute_dataset_statistics(files)
    print(f"{split_name}: {len(files)} files, {stats.vocabulary_size} glosses")
```

### Quality Check Pipeline

```python
from sltk.utils import compute_pose_coverage, compute_dataset_statistics
from pathlib import Path

pose_dir = Path("poses/")
annotation_dir = Path("annotations/")

# Check pose coverage
low_coverage = []
for h5_file in pose_dir.glob("*.h5"):
    coverage = compute_pose_coverage(h5_file)
    if coverage["coverage_pct"] < 90:
        low_coverage.append((h5_file.stem, coverage["coverage_pct"]))

print(f"Files with low coverage ({len(low_coverage)}):")
for name, pct in sorted(low_coverage, key=lambda x: x[1]):
    print(f"  {name}: {pct:.1f}%")

# Check annotation statistics
stats = compute_dataset_statistics(list(annotation_dir.glob("*.eaf")))
print(f"\nVocabulary hapax legomena: {stats.hapax_legomena} ({stats.hapax_ratio:.1%})")
```
