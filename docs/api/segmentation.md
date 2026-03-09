# Segmentation Module

Automatic sign boundary detection in continuous videos.

> **See also:** [Segmentation Pipeline Documentation](segmentation-pipeline.md) for detailed information on confidence scores, boundary uncertainties, and multi-threshold segmentation.

## Overview

The segmentation module provides transformer-based sign boundary detection for continuous sign language videos. It identifies where individual signs start and end within a video stream.

### Key Features

- **Confidence Scores**: Per-segment confidence based on softmax probabilities
- **Boundary Uncertainty**: Estimates of boundary timing precision
- **Multi-threshold Segmentation**: Analyze sensitivity with different detection thresholds
- **Post-processing**: Merge adjacent segments and filter by confidence

## SignSegmenter

### Initialization

```python
from sltk.segmentation import SignSegmenter

# Initialize with model path
segmenter = SignSegmenter(
    model_path="/path/to/checkpoint.ckpt",
    config_path="/path/to/config.yaml",  # Optional
    device="cuda",
)

# Or initialize empty and load later
segmenter = SignSegmenter(device="cuda")
segmenter.load_model("/path/to/checkpoint.ckpt")
```

### Segmenting from Features

```python
import numpy as np
from sltk.segmentation import SignSegmenter

# Load or compute features
angle_features = np.load("angles.npy")   # (T, 104)
hamer_features = np.load("hamer.npy")    # (T, 288)

# Run segmentation
segments = segmenter.segment(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
    min_segment_duration=0.1,
)

print(f"Found {len(segments)} signs")
for seg in segments:
    print(f"  {seg.start:.2f}s - {seg.end:.2f}s")
```

### Segmenting from Files

```python
# Segment directly from feature files
segments = segmenter.segment_from_files(
    angle_path="video_angles.pt",
    hamer_path="video_hamer.lzma",
    fps=25.0,
    min_segment_duration=0.1,
)

# Export to ELAN
segments.to_elan("output.eaf", video_path="video.mp4")
```

---

## Convenience Functions

### segment_video

One-line segmentation from feature files:

```python
from sltk.segmentation import segment_video

segments = segment_video(
    angle_path="features/angles/video.pt",
    hamer_path="features/hamer/video.lzma",
    model_path="/path/to/model.ckpt",  # Optional, uses default
    fps=25.0,
    min_segment_duration=0.1,
    device="cuda",
)
```

### postprocess_segments

Merge close segments and clean up predictions:

```python
from sltk.segmentation import segment_video, postprocess_segments

# Get raw segments
raw_segments = segment_video(angle_path, hamer_path)

# Post-process
clean_segments = postprocess_segments(
    raw_segments,
    merge_threshold=0.15,  # Merge segments with gaps <= 150ms
    min_gap=0.05,          # Minimum gap to preserve
)

print(f"Reduced from {len(raw_segments)} to {len(clean_segments)} segments")
```

---

## Full Pipeline Example

```python
from sltk.extraction import MediaPipeExtractor, WiLoRExtractor
from sltk.processing import compute_angle_features, compute_hamer_features
from sltk.segmentation import SignSegmenter, postprocess_segments

# Extract poses
mp_extractor = MediaPipeExtractor()
mp_extractor.load_model()
mp_result = mp_extractor.extract_from_video("video.mp4")
mp_extractor.close()

wilor_extractor = WiLoRExtractor()
wilor_extractor.load_model()
wilor_result = wilor_extractor.extract_from_video("video.mp4")

# Compute features
angle_features = compute_angle_features(
    mp_result.body_poses,
    wilor_result.hand_poses,
)
hamer_features = compute_hamer_features(wilor_result.poses)

# Segment
segmenter = SignSegmenter()
segmenter.load_model("/path/to/model.ckpt")

segments = segmenter.segment(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
)

# Post-process and export
segments = postprocess_segments(segments, merge_threshold=0.1)
segments.to_elan("video_segments.eaf", video_path="video.mp4")
```

---

## Model Output Format

The segmenter classifies each frame into three categories:

| Token | Value | Description |
|-------|-------|-------------|
| `OUT_SIGN` | 0 | Background / no sign |
| `IN_SIGN` | 1 | Inside active sign |
| `BEGIN` | 2 | Sign boundary marker |

Segments are created from contiguous regions of `IN_SIGN` or `BEGIN` tokens.

---

## Feature Requirements

The segmenter expects two feature types:

### Angle Features
- Shape: `(T, 104)`
- Composed of:
  - Body angles: 22 features
  - Right hand angles: 41 features
  - Left hand angles: 41 features

### HaMeR Features
- Shape: `(T, 288)`
- MANO-based hand representation features

Both feature arrays should have the same number of frames (T).

---

## Confidence and Uncertainty

### Per-Segment Confidence

Segments now include confidence scores (0-1) computed from model probabilities:

```python
segments = segmenter.segment(
    angle_features, hamer_features,
    compute_confidence=True,  # Default
)

for seg in segments:
    print(f"{seg.start:.2f}s - {seg.end:.2f}s: conf={seg.confidence:.2f}")
```

### Boundary Uncertainty

Get detailed uncertainty estimates at segment boundaries:

```python
result = segmenter.segment_with_details(
    angle_features, hamer_features,
    fps=25.0,
)

for seg, unc in zip(result["segments"], result["boundary_uncertainties"]):
    print(f"Segment {seg.start:.2f}s - {seg.end:.2f}s")
    print(f"  Start uncertainty: {unc['start_uncertainty']:.3f}")
    print(f"  End uncertainty: {unc['end_uncertainty']:.3f}")
```

### Multi-Threshold Segmentation

Compare segmentation at different sensitivity levels:

```python
results = segmenter.segment_multi_threshold(
    angle_features, hamer_features,
    thresholds=[0.3, 0.5, 0.7],
)

for threshold, segs in results.items():
    print(f"Threshold {threshold}: {len(segs)} segments")
```

---

## REST API

The `/api/segments/detect` endpoint supports enhanced parameters:

```json
{
    "angle_features_path": "/path/to/angles.pt",
    "hamer_features_path": "/path/to/hamer.lzma",
    "fps": 25.0,
    "compute_confidence": true,
    "include_uncertainties": true,
    "thresholds": [0.3, 0.5, 0.7]
}
```

See [Segmentation Pipeline](segmentation-pipeline.md) for full API documentation.
