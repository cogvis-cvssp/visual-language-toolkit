# Segmentation Pipeline Documentation

This document provides a comprehensive guide to the sign language video segmentation pipeline in SLTK.

## Overview

The segmentation module uses a transformer-based model to detect sign boundaries in continuous sign language videos. The pipeline processes pre-extracted features (body angles + HaMeR hand features) and outputs temporal segments with confidence scores and boundary uncertainty estimates.

## Architecture

```
Input Video
    │
    ▼
┌─────────────────────────────────┐
│  Feature Extraction             │
│  ├── MediaPipe/Uplift → Angles  │
│  └── WiLoR/HaMeR → Hand Feats   │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│  Feature Preparation            │
│  ├── Angle features (T, 104)    │
│  └── HaMeR features (T, 288)    │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│  SignSegmentor Model            │
│  ├── Input Projection           │
│  ├── Transformer Encoder        │
│  └── Classification Head        │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│  Post-Processing                │
│  ├── Frame predictions → Segs   │
│  ├── Confidence computation     │
│  └── Boundary uncertainty       │
└─────────────────────────────────┘
    │
    ▼
Output: SegmentList with confidence
```

## Feature Requirements

### Angle Features
- **Shape**: `(T, 104)` where T is the number of frames
- **Components**:
  - Body angles: 22 features (joint angles from body pose)
  - Right hand angles: 41 features (joint angles from right hand)
  - Left hand angles: 41 features (joint angles from left hand)

### HaMeR Features
- **Shape**: `(T, 288)`
- **Description**: MANO-based hand representation features from HaMeR/WiLoR extraction
- **Contains**: Hand shape parameters, pose parameters, and global orientation

## Model Output

The segmentation model produces per-frame classifications into three categories:

| Token | Value | Description |
|-------|-------|-------------|
| `OUT_SIGN` | 0 | Background / no sign activity |
| `IN_SIGN` | 1 | Inside an active sign |
| `BEGIN` | 2 | Sign boundary marker |

Segments are created by finding contiguous regions of `IN_SIGN` or `BEGIN` tokens.

## Confidence Score Computation

Confidence scores are computed from the model's softmax probabilities:

1. For each frame, the model outputs logits for 3 classes
2. Softmax is applied to get per-frame class probabilities
3. For each segment, confidence is computed as:

```
confidence = mean(P(IN_SIGN) + P(BEGIN)) for all frames in segment
```

This represents the average probability that each frame belongs to an active sign region.

## Boundary Uncertainty Estimation

Boundary uncertainty quantifies how confident the model is about the exact timing of segment boundaries:

1. For each boundary (start/end), analyze frames within a window (default: 5 frames)
2. Compute the standard deviation of active probabilities in the window
3. Higher standard deviation indicates more uncertainty about the boundary location

```python
# Example uncertainty computation
start_window = frame_probs[start_frame-5:start_frame+5]
active_probs = start_window[:, IN_SIGN] + start_window[:, BEGIN]
start_uncertainty = std(active_probs)
```

## API Endpoints

### POST /api/segments/detect

Run automatic segmentation on pre-extracted features.

**Request Body:**
```json
{
    "angle_features_path": "/path/to/angles.pt",
    "hamer_features_path": "/path/to/hamer.lzma",
    "fps": 25.0,
    "min_segment_duration": 0.1,
    "model_path": null,
    "compute_confidence": true,
    "include_uncertainties": false,
    "thresholds": null
}
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `angle_features_path` | string | required | Path to angle features file (.pt) |
| `hamer_features_path` | string | required | Path to HaMeR features file (.lzma) |
| `fps` | float | 25.0 | Video frame rate |
| `min_segment_duration` | float | 0.1 | Minimum segment duration in seconds |
| `model_path` | string | null | Path to model checkpoint (uses bundled if null) |
| `compute_confidence` | bool | true | Whether to compute per-segment confidence |
| `include_uncertainties` | bool | false | Whether to include boundary uncertainties |
| `thresholds` | list[float] | null | Optional thresholds for multi-threshold segmentation |

**Response:**
```json
{
    "segments": [
        {
            "start": 1.5,
            "end": 2.3,
            "label": null,
            "confidence": 0.87,
            "tier": "Sign"
        }
    ],
    "count": 15,
    "boundary_uncertainties": [
        {
            "segment_start": 1.5,
            "segment_end": 2.3,
            "start_uncertainty": 0.12,
            "end_uncertainty": 0.08,
            "mean_uncertainty": 0.10
        }
    ],
    "multi_threshold_results": {
        "0.3": [...],
        "0.5": [...],
        "0.7": [...]
    }
}
```

## Python API

### Basic Usage

```python
from sltk.segmentation import SignSegmenter, segment_video

# One-line segmentation
segments = segment_video(
    angle_path="features/angles.pt",
    hamer_path="features/hamer.lzma",
    fps=25.0,
    min_segment_duration=0.1,
)

# Access confidence scores
for seg in segments:
    print(f"{seg.start:.2f}s - {seg.end:.2f}s: confidence={seg.confidence:.2f}")
```

### Advanced Usage with Confidence and Uncertainty

```python
import numpy as np
from sltk.segmentation import SignSegmenter

# Initialize segmenter
segmenter = SignSegmenter(device="cuda")
segmenter.load_model("/path/to/checkpoint.ckpt")

# Load features
angle_features = np.load("angles.npy")  # (T, 104)
hamer_features = np.load("hamer.npy")   # (T, 288)

# Get detailed results
result = segmenter.segment_with_details(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
    min_segment_duration=0.1,
)

# Access results
segments = result["segments"]
frame_predictions = result["frame_predictions"]
frame_confidences = result["frame_confidences"]
uncertainties = result["boundary_uncertainties"]

# Print segments with uncertainty
for seg, unc in zip(segments, uncertainties):
    print(f"Segment: {seg.start:.2f}s - {seg.end:.2f}s")
    print(f"  Confidence: {seg.confidence:.2f}")
    print(f"  Start uncertainty: {unc['start_uncertainty']:.3f}")
    print(f"  End uncertainty: {unc['end_uncertainty']:.3f}")
```

### Multi-Threshold Segmentation

Use multiple probability thresholds to analyze segmentation sensitivity:

```python
# Get segments at different confidence levels
results = segmenter.segment_multi_threshold(
    angle_features=angle_features,
    hamer_features=hamer_features,
    fps=25.0,
    thresholds=[0.3, 0.5, 0.7, 0.9],
)

# Compare results
for threshold, segs in results.items():
    print(f"Threshold {threshold}: {len(segs)} segments")

# Lower thresholds = more sensitive = more segments
# Higher thresholds = more conservative = fewer, higher-confidence segments
```

## Configuration Options

### Model Configuration

The segmenter accepts a YAML configuration file:

```yaml
model:
  hidden_size: 512      # Transformer hidden dimension
  ff_size: 1024         # Feed-forward layer size
  num_heads: 4          # Number of attention heads
  num_layers: 4         # Number of transformer layers
  dropout: 0.2          # Dropout rate

data:
  window_size: 50       # Processing window size (frames)
  stride: 50            # Window stride
  subsample_pose: 2     # Subsampling factor for poses
```

### Default Model Paths

The segmenter looks for model weights in these locations (in order):

1. Bundled weights via `sltk.extraction.weights.get_weight_path("segmentor")`
2. `~/.sltk/weights/segmentor/*.ckpt`
3. `~/Projects/SignSegmentor/checkpoints/*.ckpt`

## Post-Processing

### Merging Adjacent Segments

```python
from sltk.segmentation import postprocess_segments

# Merge segments with gaps smaller than 150ms
processed = postprocess_segments(
    segments,
    merge_threshold=0.15,
)

print(f"Reduced from {len(segments)} to {len(processed)} segments")
```

### Filtering by Confidence

```python
# Keep only high-confidence segments
high_conf = segments.filter_by_confidence(min_confidence=0.8)

# Keep only longer segments
long_segs = segments.filter_by_duration(min_duration=0.5)
```

## Best Practices

### 1. Feature Alignment
Ensure angle and HaMeR features have the same number of frames. The segmenter aligns to the minimum length but may produce artifacts at boundaries.

### 2. Frame Rate
Always specify the correct frame rate. The segmenter converts frame indices to timestamps using fps.

### 3. Minimum Duration
Set `min_segment_duration` appropriately:
- Too low (< 0.05s): May detect noise as segments
- Too high (> 0.3s): May miss short signs

### 4. Confidence Thresholds
Use confidence scores for filtering:
- `> 0.9`: Very high confidence
- `0.7 - 0.9`: High confidence
- `0.5 - 0.7`: Medium confidence
- `< 0.5`: Low confidence (consider excluding)

### 5. Boundary Uncertainty
Use boundary uncertainty to identify segments that may need manual review:
- Low uncertainty (< 0.15): Well-defined boundaries
- Medium uncertainty (0.15 - 0.25): Some ambiguity
- High uncertainty (> 0.25): Boundaries may be inaccurate

## Evaluation Metrics

Use the segmentation metrics module to evaluate predictions:

```python
from sltk.metrics.segmentation import segmentation_metrics, boundary_f1

# Compare predicted and ground truth segments
metrics = segmentation_metrics(
    predictions=predicted_segments,
    references=ground_truth_segments,
    tolerance_sec=0.1,
)

print(f"Boundary Precision: {metrics['boundary_precision']:.2f}")
print(f"Boundary Recall: {metrics['boundary_recall']:.2f}")
print(f"Boundary F1: {metrics['boundary_f1']:.2f}")
print(f"Mean IoU: {metrics['mean_iou']:.2f}")
```

## Troubleshooting

### Common Issues

1. **"Model not loaded"**: Call `load_model()` before segmenting
2. **Memory errors**: Reduce batch size or process shorter segments
3. **No segments detected**: Lower `min_segment_duration` or check feature quality
4. **All low confidence**: Model may not be well-calibrated for the data domain

### Performance Tips

- Use GPU for faster inference (`device="cuda"`)
- Process multiple videos in batch when possible
- Skip confidence computation if not needed (`compute_confidence=False`)
