# Visual Language Toolkit (VLTK)

A Python toolkit for sign language research: unified data loading, feature extraction, evaluation metrics, and ELAN integration.

## Installation

```bash
# Core (data loading, formats, ELAN I/O)
pip install -e .

# With pose extraction
pip install -e ".[mediapipe]"

# With metrics
pip install -e ".[metrics]"

# With analysis tools
pip install -e ".[analysis]"

# Everything
pip install -e ".[all]"

# Development
pip install -e ".[dev]"
```

## Quick Start

```python
from vltk.data import PoseSequence, Segment, SegmentList
from vltk.io import read_eaf, write_eaf

# Load poses from H5 file
poses = PoseSequence.load("video_wilor.h5", format="wilor", fps=25)
print(f"Loaded {poses.num_frames} frames, {poses.num_keypoints} keypoints")

# Slice by time
subset = poses.slice_time(1.0, 3.5)  # 1.0s to 3.5s

# Load ELAN annotations
segments = read_eaf("annotations.eaf", tiers=["Gloss"])
print(f"Found {len(segments)} segments across {len(segments.tiers)} tiers")

# Create segments and export to ELAN
new_segments = SegmentList([
    Segment(start=0.0, end=1.5, label="HELLO", tier="Gloss"),
    Segment(start=1.5, end=3.0, label="WORLD", tier="Gloss"),
])
write_eaf(new_segments, "output.eaf", video_path="source.mp4")
```

## Supported Data Formats

### Pose Formats
- **WiLoR**: MANO hand model (21 keypoints per hand, rotation matrices)
- **NLF/SMPL-X**: Full body model (55 joints, axis-angle rotations)
- **MediaPipe**: Holistic pose (33 body + 21×2 hands + 468 face)

### Dataset Formats
- **H5**: Primary storage for extracted features (WiLoR, SMPL-X)
- **ELAN .eaf**: Linguistic annotations (read/write)
- **JSON/CSV**: Dataset metadata and annotations

## CLI Usage

```bash
# Convert between formats
vltk convert input.npy output.h5 --from mediapipe --to wilor --fps 25

# Evaluate predictions
vltk evaluate predictions.txt references.txt --task translation

# Export to ELAN
vltk to-elan segments.json --video source.mp4 --output annotations.eaf

# Import from ELAN
vltk from-elan annotations.eaf --output segments.json --tier Gloss
```

## Modules

- **vltk.data**: Core data structures (PoseSequence, Segment, Sample)
- **vltk.data.datasets**: Dataset loaders (BOBSL, How2Sign, BSLCP, etc.)
- **vltk.extraction**: Pose extraction wrappers (MediaPipe, WiLoR, NLF)
- **vltk.segmentation**: Automatic segmentation
- **vltk.metrics**: Translation and segmentation metrics
- **vltk.analysis**: Clustering, embeddings, visualization
- **vltk.io**: ELAN, H5, and other I/O utilities

## Data Paths

Features (pre-extracted):
```
/vol/research/SignFeaturePool/features2/{dataset}/{wilor,smpl}/
```

Raw datasets:
```
/vol/research/datasets/{singlevideo,multiview,mixedmode}/{dataset}/
```

## License

MIT
