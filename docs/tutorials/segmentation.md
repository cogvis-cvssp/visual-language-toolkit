# Automatic Segmentation Tutorial

This tutorial covers automatic sign boundary detection using SLTK's segmentation module.

## Overview

Sign segmentation identifies where individual signs begin and end within continuous signing. SLTK provides a transformer-based segmenter trained on sign language corpora.

## Prerequisites

1. **Extracted poses**: MediaPipe and WiLoR outputs
2. **Computed features**: Angle and HaMeR features
3. **Model checkpoint**: Trained segmentation model

## Quick Start

```python
from sltk.segmentation import segment_video

# Segment from pre-computed features
segments = segment_video(
    angle_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
    model_path="/path/to/segmentation_model.ckpt",
    fps=25.0,
    min_segment_duration=0.1,  # Minimum 100ms per sign
)

print(f"Found {len(segments)} signs")

# Export to ELAN for annotation
segments.to_elan("video_segments.eaf", video_path="video.mp4")
```

## Step-by-Step Pipeline

### 1. Extract Poses

```python
from sltk.extraction import MediaPipeExtractor, WiLoRExtractor

# MediaPipe for body
mp_extractor = MediaPipeExtractor()
mp_extractor.load_model()
mp_result = mp_extractor.extract_from_video("video.mp4")
mp_result.poses.save("poses/video_mediapipe.h5")
mp_extractor.close()

# WiLoR for hands
wilor_extractor = WiLoRExtractor()
wilor_extractor.load_model()
wilor_result = wilor_extractor.extract_from_video("video.mp4")
wilor_result.save("poses/video_wilor.h5")
```

### 2. Compute Features

```python
from sltk.processing import load_features_from_h5, save_features

# Load poses and compute features
angle_features, hamer_features = load_features_from_h5(
    mediapipe_path="poses/video_mediapipe.h5",
    wilor_path="poses/video_wilor.h5",
)

# Save features
save_features(
    angle_features=angle_features,
    hamer_features=hamer_features,
    angles_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
)

print(f"Angle features: {angle_features.shape}")   # (T, 104)
print(f"HaMeR features: {hamer_features.shape}")   # (T, 288)
```

### 3. Run Segmentation

```python
from sltk.segmentation import SignSegmenter

# Initialize segmenter
segmenter = SignSegmenter(device="cuda")
segmenter.load_model("/path/to/checkpoint.ckpt")

# Segment
segments = segmenter.segment(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
    min_segment_duration=0.1,
)

print(f"Detected {len(segments)} sign boundaries")
```

### 4. Post-Process Results

```python
from sltk.segmentation import postprocess_segments

# Merge close segments
clean_segments = postprocess_segments(
    segments,
    merge_threshold=0.15,  # Merge segments with gaps <= 150ms
    min_gap=0.05,          # Preserve gaps >= 50ms
)

print(f"After post-processing: {len(clean_segments)} segments")
```

### 5. Export Results

```python
# Export to ELAN (opens in ELAN software)
clean_segments.to_elan(
    "output/video_segments.eaf",
    video_path="video.mp4",
)

# Export to JSON
import json
with open("output/video_segments.json", "w") as f:
    json.dump([
        {
            "start": s.start,
            "end": s.end,
            "duration": s.duration,
        }
        for s in clean_segments
    ], f, indent=2)
```

## Using SignSegmenter Class

For more control, use the `SignSegmenter` class directly:

```python
from sltk.segmentation import SignSegmenter

# Initialize
segmenter = SignSegmenter(
    model_path="/path/to/model.ckpt",
    config_path="/path/to/config.yaml",  # Optional
    device="cuda",
)

# Segment from feature arrays
segments = segmenter.segment(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
    min_segment_duration=0.1,
)

# Or segment from files
segments = segmenter.segment_from_files(
    angle_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
    fps=25.0,
    min_segment_duration=0.1,
)
```

## Batch Processing

Process multiple videos:

```python
from pathlib import Path
from sltk.segmentation import SignSegmenter, postprocess_segments

# Initialize once
segmenter = SignSegmenter(device="cuda")
segmenter.load_model("/path/to/model.ckpt")

angles_dir = Path("features/angles/")
hamer_dir = Path("features/hamer/")
output_dir = Path("segments/")
output_dir.mkdir(exist_ok=True)

for angle_file in angles_dir.glob("*.pt"):
    stem = angle_file.stem
    hamer_file = hamer_dir / f"{stem}.lzma"

    if not hamer_file.exists():
        print(f"Skipping {stem}: missing HaMeR features")
        continue

    # Segment
    segments = segmenter.segment_from_files(
        angle_path=angle_file,
        hamer_path=hamer_file,
        fps=25.0,
    )

    # Post-process
    segments = postprocess_segments(segments, merge_threshold=0.1)

    # Export
    segments.to_elan(output_dir / f"{stem}.eaf")
    print(f"✓ {stem}: {len(segments)} segments")
```

## Evaluation

Evaluate against ground truth annotations:

```python
from sltk.metrics import segmentation_metrics
from sltk.io import read_eaf

# Load predictions and references
predictions = read_eaf("output/video_segments.eaf")
references = read_eaf("annotations/video_ground_truth.eaf")

# Compute metrics
results = segmentation_metrics(
    predictions,
    references,
    tolerance_sec=0.1,  # 100ms boundary tolerance
)

print(f"Boundary Precision: {results['boundary_precision']:.3f}")
print(f"Boundary Recall: {results['boundary_recall']:.3f}")
print(f"Boundary F1: {results['boundary_f1']:.3f}")
print(f"Mean IoU: {results['mean_iou']:.3f}")
```

## Visualization

View segmentation results:

```python
from sltk.visualisation import plot_segments, plot_segment_comparison

# Plot predictions
fig = plot_segments(
    predictions,
    duration=60.0,
    figsize=(14, 4),
    title="Predicted Segments",
)
fig.savefig("predicted_timeline.png")

# Compare with ground truth
fig = plot_segment_comparison(
    predictions,
    references,
    duration=60.0,
    labels=["Predicted", "Ground Truth"],
)
fig.savefig("comparison.png")
```

## Configuration

### Model Configuration

The segmenter uses these default parameters:

```python
config = {
    "model": {
        "hidden_size": 512,
        "ff_size": 1024,
        "num_heads": 4,
        "num_layers": 4,
        "dropout": 0.2,
    },
    "data": {
        "window_size": 50,
        "stride": 50,
        "subsample_pose": 2,
    }
}
```

You can override with a YAML config file:

```yaml
# config.yaml
model:
  hidden_size: 512
  num_layers: 6

data:
  window_size: 64
  subsample_pose: 1
```

### Tuning Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_segment_duration` | 0.1s | Minimum sign duration |
| `merge_threshold` | 0.15s | Maximum gap to merge segments |
| `fps` | 25.0 | Video frame rate |

## Troubleshooting

### Out of Memory

Reduce batch size or process in chunks:

```python
import numpy as np

# Process in chunks
chunk_size = 5000  # frames
all_segments = []

for i in range(0, len(angle_features), chunk_size):
    chunk_angles = angle_features[i:i+chunk_size]
    chunk_hamer = hamer_features[i:i+chunk_size]

    segments = segmenter.segment(
        chunk_angles,
        chunk_hamer,
        fps=25.0,
    )

    # Adjust timestamps
    offset = i / 25.0
    for seg in segments:
        seg.start += offset
        seg.end += offset

    all_segments.extend(segments)
```

### Feature Length Mismatch

Ensure angle and HaMeR features have the same number of frames:

```python
# Align feature lengths
min_len = min(len(angle_features), len(hamer_features))
angle_features = angle_features[:min_len]
hamer_features = hamer_features[:min_len]
```

## Next Steps

After segmentation:

1. **Add glosses**: Open ELAN file and annotate with gloss labels
2. **Linguistic analysis**: Analyze vocabulary and patterns
3. **Model training**: Use segmented data for training
