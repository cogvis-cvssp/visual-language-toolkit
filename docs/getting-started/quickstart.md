# Quick Start

Get up and running with SLTK in 5 minutes.

## Your First Dataset

Let's load a sign language dataset and explore its contents.

### Loading WLASL (Isolated Signs)

```python
from sltk.data.datasets import WLASLDataset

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
from sltk.data.datasets import BSLCPDataset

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

## Pose Extraction

Extract pose features from videos using WiLoR (3D hands), NLF (full body), or TEASER (face):

```python
from sltk.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()  # downloads weights on first use (prompts for confirmation)
    result = ext.extract_from_video("video.mp4", "video_wilor.h5")

print(f"Frames: {result.num_frames}")
print(f"Hand detections: {result.num_detections}")
print(f"FPS: {result.fps}")
```

Or use MediaPipe for lightweight CPU-based extraction:

```python
from sltk.extraction.mediapipe import MediaPipeExtractor

with MediaPipeExtractor() as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_mediapipe.h5")

if result.success:
    print(f"Frames: {result.num_frames}")
else:
    print(f"Extraction failed: {result.errors}")
```

See the [Extraction Tutorial](../tutorials/extraction.md) for detailed configuration of the four extractors (WiLoR, NLF, TEASER, MediaPipe). New to the data structures? Read [Core Data Types](../concepts/data-types.md) and [Runners](../concepts/runners.md) first.

## Next Steps

- **[End-to-End Pipeline](../tutorials/full_pipeline.md)** — Video to multi-tier ELAN file (the main workflow)
- **[Pose Extraction](../tutorials/extraction.md)** — WiLoR hands, NLF body, TEASER face
- **[Sign Segmentation](../tutorials/segmentation.md)** — Automatic sign boundary detection
- **[Gloss Spotting](../tutorials/similarity.md)** — Dictionary matching with SignRep
- **[Non-Manual Signals](../tutorials/nms.md)** — Blinks, nods, mouth, gaze detection
- **[ELAN Files](../tutorials/elan.md)** — Reading, writing, and merging annotations
- [Configuration](configuration.md) — Configure paths and settings
