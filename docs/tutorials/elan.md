# Working with ELAN Files

This tutorial covers reading, writing, and manipulating ELAN annotation files (.eaf) with SLTK.

## Overview

ELAN is a standard tool for sign language annotation. SLTK provides full support for:

- Reading ELAN files and extracting segments
- Writing segments to ELAN format
- Round-trip conversion and modification
- Batch processing of annotation files

## Reading ELAN Files

### Basic Reading

```python
from sltk.io import read_eaf

# Read all annotations
segments = read_eaf("annotations.eaf")

print(f"Loaded {len(segments)} segments")
print(f"Tiers: {segments.tiers}")

# Iterate over segments
for seg in segments:
    print(f"{seg.start:.2f}s - {seg.end:.2f}s: {seg.label} (tier: {seg.tier})")
```

### Filtering by Tier

```python
# Read specific tiers only
gloss_segments = read_eaf(
    "annotations.eaf",
    tiers=["Gloss", "DominantHand"],
)

# Or filter after loading
all_segments = read_eaf("annotations.eaf")
gloss_only = all_segments.filter_by_tier("Gloss")
```

### Including Empty Annotations

```python
# Include empty/placeholder annotations
all_segments = read_eaf(
    "annotations.eaf",
    include_empty=True,
)
```

### Getting Metadata

```python
from sltk.io import get_eaf_tiers, get_eaf_metadata

# List tiers without loading all data
tiers = get_eaf_tiers("annotations.eaf")
print(f"Available tiers: {tiers}")

# Get file metadata
metadata = get_eaf_metadata("annotations.eaf")
print(f"Author: {metadata['author']}")
print(f"Date: {metadata['date']}")
print(f"Media files: {metadata['media_files']}")
```

## The Segment Class

Each segment contains:

```python
seg = segments[0]

# Timing
seg.start      # Start time in seconds
seg.end        # End time in seconds
seg.duration   # Duration in seconds

# Content
seg.label      # Annotation text
seg.tier       # Tier name

# Optional
seg.confidence # Confidence score (if available)
seg.metadata   # Additional metadata dict
```

### Segment Methods

```python
# Check overlap
if seg1.overlaps(seg2):
    print("Segments overlap")

# Compute intersection-over-union
iou = seg1.iou(seg2)
print(f"IoU: {iou:.3f}")

# Check containment
if seg1.contains(seg2):
    print("seg1 contains seg2")
```

## The SegmentList Class

SegmentList provides collection operations:

```python
from sltk.data import SegmentList

# Create from list
segments = SegmentList([seg1, seg2, seg3])

# Basic operations
len(segments)           # Number of segments
segments[0]             # Access by index
segments[0:10]          # Slicing

# Filtering
gloss_segs = segments.filter_by_tier("Gloss")
hello_segs = segments.filter_by_label("HELLO")

# Sorting
sorted_segs = segments.sorted()  # By start time

# Get unique tiers
tiers = segments.tiers
```

## Writing ELAN Files

### Basic Writing

```python
from sltk.io import write_eaf
from sltk.data import Segment, SegmentList

# Create segments
segments = SegmentList([
    Segment(0.0, 1.5, "HELLO", tier="Gloss"),
    Segment(1.5, 3.0, "WORLD", tier="Gloss"),
    Segment(0.0, 1.5, "greeting", tier="Translation"),
])

# Write to file
write_eaf(
    segments,
    "output.eaf",
    video_path="source.mp4",  # Link to video
    author="SLTK",
)
```

### Using SegmentList Method

```python
# Equivalent method on SegmentList
segments.to_elan(
    "output.eaf",
    video_path="source.mp4",
)
```

### From Automatic Segmentation

```python
from sltk.segmentation import segment_video

# Get predicted segments
segments = segment_video(
    angle_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
)

# Export for manual annotation
segments.to_elan(
    "predictions.eaf",
    video_path="video.mp4",
)
```

## Round-Trip Conversion

Load, modify, and save:

```python
from sltk.io import read_eaf, write_eaf

# Load
segments = read_eaf("input.eaf")

# Filter to specific tier
gloss_only = segments.filter_by_tier("Gloss")

# Modify labels
for seg in gloss_only:
    seg.label = seg.label.upper()

# Save
write_eaf(gloss_only, "output.eaf")
```

## Batch Processing

### Process Multiple Files

```python
from pathlib import Path
from sltk.io import read_eaf

eaf_dir = Path("annotations/")
output_dir = Path("processed/")
output_dir.mkdir(exist_ok=True)

for eaf_file in eaf_dir.glob("*.eaf"):
    # Load
    segments = read_eaf(eaf_file)

    # Process (filter to Gloss tier)
    filtered = segments.filter_by_tier("Gloss")

    # Save
    output_file = output_dir / eaf_file.name
    filtered.to_elan(output_file)

    print(f"Processed {eaf_file.name}: {len(filtered)} segments")
```

### Merge Annotations

```python
from sltk.io import read_eaf, write_eaf
from sltk.data import SegmentList

# Load from multiple files
all_segments = SegmentList()

for eaf_file in eaf_files:
    segments = read_eaf(eaf_file)

    # Add source file to metadata
    for seg in segments:
        seg.metadata["source_file"] = eaf_file.stem

    all_segments.extend(list(segments))

# Sort and save
all_segments.sort()
write_eaf(all_segments, "merged.eaf")
```

### Export to CSV

```python
import csv
from sltk.io import read_eaf

with open("segments.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "start", "end", "duration", "label", "tier"])

    for eaf_file in eaf_files:
        segments = read_eaf(eaf_file)
        for seg in segments:
            writer.writerow([
                eaf_file.stem,
                f"{seg.start:.3f}",
                f"{seg.end:.3f}",
                f"{seg.duration:.3f}",
                seg.label,
                seg.tier,
            ])
```

## Alignment Operations

### Align Poses with Segments

```python
from sltk.io import read_eaf, load_poses_h5

segments = read_eaf("annotations.eaf")
poses = load_poses_h5("poses.h5")

for seg in segments:
    # Convert time to frame indices
    start_frame = int(seg.start * poses.fps)
    end_frame = int(seg.end * poses.fps)

    # Extract segment poses
    segment_poses = poses[start_frame:end_frame]
    print(f"{seg.label}: {segment_poses.num_frames} frames")
```

### Create Time-Aligned Features

```python
import numpy as np

def segment_to_features(segment, poses):
    """Extract features for a single segment."""
    start_frame = int(segment.start * poses.fps)
    end_frame = int(segment.end * poses.fps)

    segment_poses = poses[start_frame:end_frame]

    # Flatten to feature vector
    features = segment_poses.data.reshape(-1)

    return features

# Process all segments
features_list = []
labels = []

for seg in segments:
    feat = segment_to_features(seg, poses)
    features_list.append(feat)
    labels.append(seg.label)
```

## CLI Commands

### View File Info

```bash
sltk info annotations.eaf
```

Output:
```
ELAN File: annotations.eaf
  Author: researcher
  Tiers: Gloss, Translation
  Total segments: 150
    Gloss: 120 segments
    Translation: 30 segments
```

### Convert Formats

```bash
# ELAN to JSON
sltk from-elan annotations.eaf -o segments.json

# JSON to ELAN
sltk to-elan segments.json -o output.eaf --video source.mp4
```

### Filter Tiers

```bash
# Extract specific tiers
sltk from-elan annotations.eaf --tier Gloss --tier Translation -o filtered.json
```

## Common Patterns

### Vocabulary Extraction

```python
from collections import Counter
from sltk.io import read_eaf

vocab = Counter()

for eaf_file in eaf_files:
    segments = read_eaf(eaf_file)
    gloss_segs = segments.filter_by_tier("Gloss")

    for seg in gloss_segs:
        if seg.label:
            vocab[seg.label] += 1

print(f"Vocabulary size: {len(vocab)}")
print("Top 10 glosses:")
for gloss, count in vocab.most_common(10):
    print(f"  {gloss}: {count}")
```

### Duration Statistics

```python
import numpy as np
from sltk.io import read_eaf

durations = []

for eaf_file in eaf_files:
    segments = read_eaf(eaf_file)
    for seg in segments:
        durations.append(seg.duration)

durations = np.array(durations)
print(f"Mean: {durations.mean():.3f}s")
print(f"Std: {durations.std():.3f}s")
print(f"Min: {durations.min():.3f}s")
print(f"Max: {durations.max():.3f}s")
```

### Find Overlapping Segments

```python
def find_overlaps(segments):
    """Find all overlapping segment pairs."""
    overlaps = []
    sorted_segs = segments.sorted()

    for i, seg1 in enumerate(sorted_segs):
        for seg2 in sorted_segs[i+1:]:
            if seg2.start >= seg1.end:
                break  # No more possible overlaps
            if seg1.overlaps(seg2):
                overlaps.append((seg1, seg2))

    return overlaps

overlaps = find_overlaps(segments)
print(f"Found {len(overlaps)} overlapping pairs")
```

## Next Steps

After working with ELAN files:

1. **Linguistic analysis**: Analyze vocabulary and patterns
2. **Training data**: Export segments for ML training
3. **Quality control**: Validate and clean annotations
