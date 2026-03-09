# SignSegmenterV2 Guide

This guide explains how to use the alternative sign segmenter (`SignSegmenterV2`) that uses only WiLoR hand features.

## Overview

**SignSegmenterV2** is an alternative to the original SignSegmenter with key differences:

| Feature | Original | V2 |
|---------|----------|-----|
| **Input** | MediaPipe body + WiLoR hands | WiLoR hands only |
| **Dimensions** | 104 (angles) + 288 (HaMeR) | 192 (WiLoR axis-angle) |
| **Architecture** | Transformer (8 layers) | Transformer (4 layers) |
| **Body pose** | Required (MediaPipe/NLF) | Not required |
| **Calibration** | Trained on dataset A | Trained on dataset B |

## When to Use V2

Consider using V2 when:
- You don't have body pose extractions (MediaPipe or NLF)
- The original segmenter shows high uncertainty (>90% no-sign)
- You want faster inference (fewer layers, simpler features)
- Your data distribution matches the V2 training set

## Installation

V2 is included in SLTK. Ensure you have:
- SLTK installed: `pip install -e .`
- WiLoR extractions (H5 files with MANO parameters)
- Trained checkpoint (see `sltk/weights/segmentor_v2/README.md`)

## Usage

### Python API

```python
from sltk.segmentation import SignSegmenterV2
from sltk.processing.features import extract_wilor_features_for_segmentor_v2
from sltk.extraction.weights import get_weight_path

# Load WiLoR features
wilor_features = extract_wilor_features_for_segmentor_v2("hands_wilor.h5")

# Create segmenter
checkpoint = get_weight_path("segmentor_v2")
segmenter = SignSegmenterV2(model_path=checkpoint, device="cuda")

# Run segmentation
segments = segmenter.segment(
    wilor_features,
    fps=25.0,
    min_segment_duration=0.1,
)

# Access results
for seg in segments:
    print(f"Segment: {seg.start:.2f}s - {seg.end:.2f}s")
```

### Bridge Command

```bash
# Extract WiLoR features first
python scripts/sltk_bridge.py extract \
  --video input.mp4 \
  --extractors wilor \
  --output-dir extractions/

# Run segmentation with V2
python scripts/sltk_bridge.py segment \
  --wilor-h5 extractions/hands_wilor.h5 \
  --segmenter v2 \
  --checkpoint /path/to/segmentor_v2.ckpt \
  --fps 60 \
  --device cuda:0 \
  --output segments_v2.json
```

## Feature Format

SignSegmenterV2 expects (T, 192) features where:
- T = number of frames (after subsampling by 2)
- 192 = 2 hands × 96 dims per hand

Each hand's 96 dims contains:
- 45 dims: hand_pose (15 joints × 3 axis-angle)
- 3 dims: global_orient (wrist rotation, axis-angle)
- 48 dims: duplicated to fill 96 (for architecture compatibility)

## Comparison with Original

Run both segmenters to compare:

```python
from sltk.segmentation import SignSegmenter, SignSegmenterV2
from sltk.processing.features import load_features_from_h5, extract_wilor_features_for_segmentor_v2

# Original
angle_feats, hamer_feats = load_features_from_h5("body_mediapipe.h5", "hands_wilor.h5")
seg_orig = SignSegmenter(model_path="segmentor.ckpt")
segments_orig = seg_orig.segment(angle_feats, hamer_feats, fps=25.0)

# V2
wilor_feats = extract_wilor_features_for_segmentor_v2("hands_wilor.h5")
seg_v2 = SignSegmenterV2(model_path="segmentor_v2.ckpt")
segments_v2 = seg_v2.segment(wilor_feats, fps=25.0)

# Compare coverage
def compute_coverage(segments, total_duration):
    return sum(s.end - s.start for s in segments) / total_duration * 100

print(f"Original: {len(segments_orig)} segments, {compute_coverage(segments_orig, 6.4):.1f}% coverage")
print(f"V2:       {len(segments_v2)} segments, {compute_coverage(segments_v2, 6.4):.1f}% coverage")
```

## Post-Processing

V2 uses `label_fixes()` to refine predictions:

1. **Insert BEGIN tokens**: At the start of long IN_SIGN sequences (≥2 frames)
2. **Collapse duplicates**: Consecutive BEGIN tokens are converted to BEGIN + IN_SIGN

This ensures proper segment boundaries:
- Single BEGIN token marks start of each sign
- Consecutive IN_SIGN tokens form the sign body

## Configuration

Override default config:

```python
custom_config = {
    "window_size": 100,        # Increase for longer context
    "subsample": 1,            # No subsampling (slower)
    "hidden_size": 768,        # Larger model
    "num_layers": 8,           # Deeper network
}

segmenter = SignSegmenterV2(config=custom_config)
```

## Checkpoint Location

The checkpoint is resolved in order:
1. Explicit path: `SignSegmenterV2(model_path="/path/to/ckpt")`
2. Environment variable: `SLTK_SEGMENTOR_V2_CHECKPOINT`
3. Bundled weights: `sltk/weights/segmentor_v2/segmentor_v2.ckpt`

## Troubleshooting

### High no-sign percentage

If V2 still shows high uncertainty:
- Check WiLoR extraction quality (visualize overlays)
- Verify FPS matches training data
- Try adjusting `subsample` factor
- Consider post-processing thresholds

### Missing checkpoint

```
FileNotFoundError: Checkpoint not found
```

Solution: Set up checkpoint as described in `sltk/weights/segmentor_v2/README.md`

### Shape mismatch

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied
```

Likely cause: WiLoR features have wrong shape. Ensure you use `extract_wilor_features_for_segmentor_v2()`, not raw MANO params.

## Performance Notes

V2 is faster than original:
- Fewer layers (4 vs 8)
- Simpler features (no body angle computation)
- Only one extractor needed (WiLoR vs MediaPipe + WiLoR)

Typical speeds (NVIDIA RTX 3090):
- Original: ~150 FPS
- V2: ~250 FPS

## References

- Original segmenter: `sltk/segmentation/segmenter.py`
- V2 implementation: `sltk/segmentation/segmenter_v2.py`
- Bridge command: `scripts/sltk_bridge.py segment --segmenter v2`
- Feature extraction: `sltk/processing/features.py::extract_wilor_features_for_segmentor_v2()`
