# Quick Start

Get up and running with VLTK in 5 minutes.

## Your First Dataset

Let's load a sign language dataset and explore its contents.

### Loading WLASL (Isolated Signs)

```python
from vltk.data.datasets import WLASLDataset

# Load WLASL-100 (100 most common signs)
dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",
    num_classes=100,
)

print(f"Dataset: {dataset.NAME}")
print(f"Samples: {len(dataset)}")
print(f"Vocabulary: {len(dataset.get_vocabulary())} signs")
```

**Output:**
```
Dataset: wlasl
Samples: 1442
Vocabulary: 100 signs
```

### Accessing Samples

```python
# Get a single sample
sample = dataset[0]

print(f"ID: {sample.id}")
print(f"Sign: {sample.glosses[0]}")
print(f"Video: {sample.video_path}")

# Iterate over dataset
for i, sample in enumerate(dataset):
    if i >= 5:
        break
    print(f"{sample.id}: {sample.glosses}")
```

**Output:**
```
ID: wlasl_00001
Sign: BOOK
Video: /path/to/wlasl/videos/00001.mp4
wlasl_00001: ['BOOK']
wlasl_00002: ['BOOK']
wlasl_00003: ['DRINK']
wlasl_00004: ['COMPUTER']
wlasl_00005: ['BEFORE']
```

### Dataset Summary

```python
# Get summary statistics
summary = dataset.summary()

print(f"Name: {summary['name']}")
print(f"Split: {summary['split']}")
print(f"Samples: {summary['num_samples']}")
print(f"Tasks: {summary['tasks']}")
print(f"Languages: {summary['languages']}")
```

## Loading Continuous Sign Language Data

For continuous signing datasets with timed annotations:

```python
from vltk.data.datasets import BSLCPDataset

# Load BSLCP
dataset = BSLCPDataset(
    root="/path/to/bslcp",
    feature_root="/path/to/features",  # Optional: pre-extracted poses
    load_poses=True,
    pose_format="wilor",
)

# Access a sample with segments
sample = dataset[0]

print(f"Video: {sample.id}")
print(f"Signer: {sample.signer_id}")
print(f"Segments: {len(sample.segments)}")

# Examine annotation segments
for seg in list(sample.segments)[:5]:
    print(f"  {seg.start:.2f}s - {seg.end:.2f}s: {seg.label}")
```

**Output:**
```
Video: bslcp_001_a
Signer: signer_01
Segments: 47

  0.40s - 0.92s: HELLO
  1.05s - 1.68s: MY
  1.72s - 2.31s: NAME
  2.45s - 3.12s: WHAT
  3.25s - 3.89s: YOUR
```

## Basic Analysis

### Extract Vocabulary Statistics

```python
from vltk.analysis import lexical_statistics

# Load segments from multiple files
segments_by_file = {}
for sample in dataset:
    segments_by_file[sample.id] = list(sample.segments)

# Compute statistics
stats = lexical_statistics(segments_by_file)

print(f"Total tokens: {stats.total_tokens}")
print(f"Vocabulary size: {stats.vocabulary_size}")
print(f"Type-token ratio: {stats.type_token_ratio:.3f}")
print(f"\nTop 10 signs:")
for gloss, count in stats.top_glosses(10):
    print(f"  {gloss}: {count}")
```

### Build a Concordance

A concordance shows each occurrence of a sign with its surrounding context (KWIC = Key Word In Context):

```python
from vltk.analysis import build_concordance

# Build KWIC (Key Word In Context) view
concordance = build_concordance(
    segments_by_file,
    target_gloss="HELLO",
    context_window=3,
)

print(f"Found {len(concordance)} occurrences of HELLO:\n")
for line in concordance[:5]:
    print(line.to_kwic_string())
```

**Output:**
```
Found 23 occurrences of HELLO:

         GOOD MORNING |  HELLO  | MY NAME JOHN
              THEN IX |  HELLO  | FRIEND NICE MEET
                   IX |  HELLO  | HOW YOU TODAY
       COME-IN PLEASE |  HELLO  | WELCOME HERE IX
              SEE YOU |  HELLO  | AGAIN TOMORROW BYE
```

### Analyze Co-occurrence

Find which signs frequently appear together (collocates):

```python
from vltk.analysis import analyze_cooccurrence

# Find collocates (words that appear near target)
result = analyze_cooccurrence(
    segments_by_file,
    target_gloss="THANK-YOU",
    window_size=2,
)

print(f"'THANK-YOU' appears {result.total_occurrences} times")
print(f"\nTop collocates:")
for gloss, count in result.top_collocates(10):
    print(f"  {gloss}: {count}")
```

**Output:**
```
'THANK-YOU' appears 156 times

Top collocates:
  YOU: 89
  VERY-MUCH: 67
  HELP: 45
  FOR: 42
  WELCOME: 38
  ME: 31
  PLEASE: 28
  IX: 24
  GOOD: 19
  COME: 15
```

## Pose Extraction

Extract pose features from videos:

```python
from vltk.extraction import MediaPipeExtractor

# Create extractor
extractor = MediaPipeExtractor()
extractor.load_model()

# Extract poses from video
result = extractor.extract_from_video("video.mp4")

if result.success:
    poses = result.poses
    print(f"Frames: {poses.num_frames}")
    print(f"Keypoints: {poses.num_keypoints}")
    print(f"Shape: {poses.data.shape}")  # (T, N, C) = frames, keypoints, coords
    print(f"FPS: {poses.fps}")

    # Save poses
    poses.save("poses.h5")
else:
    print(f"Extraction failed: {result.errors}")

# Cleanup
extractor.close()
```

**Output:**
```
Frames: 150
Keypoints: 543
Shape: (150, 543, 3)
FPS: 25.0
```

!!! info "Pose Format"
    MediaPipe extracts 543 keypoints: 33 body + 468 face + 21 left hand + 21 right hand.
    Each keypoint has (x, y, z) coordinates normalized to [0, 1].

## Using the REST API

Start the API server:

```bash
uvicorn vltk.api.main:app --host 0.0.0.0 --port 8000
```

Query from Python:

```python
import requests

# Build concordance via API
response = requests.post(
    "http://localhost:8000/api/linguistic/concordance",
    json={
        "gloss": "HELLO",
        "context_window": 3,
        "elan_files": ["/path/to/file.eaf"],
    }
)

data = response.json()
print(f"Found {len(data['concordance'])} matches")
```

## Next Steps

- [Configuration](configuration.md) - Configure paths and settings
- [Frontend Setup](frontend.md) - Set up the web interface
- [API Reference](../api/overview.md) - Complete API documentation
- [Datasets](../datasets/overview.md) - Browse supported datasets
