# I/O Module

File I/O for ELAN annotations and HDF5 pose files.

## ELAN Files

Read and write ELAN annotation files (.eaf format).

### Reading ELAN Files

```python
from sltk.io import read_eaf, get_eaf_tiers, get_eaf_metadata

# Read all annotations
segments = read_eaf("annotations.eaf")
print(f"Loaded {len(segments)} segments")

for seg in segments:
    print(f"{seg.start:.2f}s - {seg.end:.2f}s: {seg.label} (tier: {seg.tier})")

# Read specific tiers only
gloss_segments = read_eaf("annotations.eaf", tiers=["Gloss", "DominantHand"])

# Include empty annotations
all_segments = read_eaf("annotations.eaf", include_empty=True)

# Get tier names without loading all data
tiers = get_eaf_tiers("annotations.eaf")
print(f"Available tiers: {tiers}")

# Get file metadata
metadata = get_eaf_metadata("annotations.eaf")
print(f"Author: {metadata['author']}")
print(f"Date: {metadata['date']}")
print(f"Media files: {metadata['media_files']}")
```

### Writing ELAN Files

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

# Or use SegmentList method
segments.to_elan("output.eaf", video_path="source.mp4")
```

### Round-trip Conversion

```python
from sltk.io import read_eaf, write_eaf

# Load, modify, save
segments = read_eaf("input.eaf")

# Filter to specific tier
gloss_only = segments.filter_by_tier("Gloss")

# Modify labels
for seg in gloss_only:
    seg.label = seg.label.upper()

# Save
write_eaf(gloss_only, "output.eaf")
```

---

## HDF5 Pose Files

Read and write pose data in HDF5 format.

### Loading Poses

```python
from sltk.io import load_poses_h5, load_h5_features, get_h5_metadata

# Load as PoseSequence
poses = load_poses_h5("video.h5")
print(f"Frames: {poses.num_frames}")
print(f"FPS: {poses.fps}")
print(f"Format: {poses.format}")

# Override FPS if needed
poses = load_poses_h5("video.h5", fps=30.0)

# Load raw features (for custom processing)
features = load_h5_features(
    "video_wilor.h5",
    features=["kpts_3d", "mano/hand_pose"],  # Specific keys
    frames=[0, 100, 200],  # Specific frames
)

# Get metadata without loading data
metadata = get_h5_metadata("video_wilor.h5")
print(f"Format: {metadata.get('format')}")
print(f"Num frames: {metadata.get('num_frames')}")
print(f"Features: {metadata.get('features')}")
```

### Saving Poses

```python
from sltk.io import save_poses_h5
from sltk.data import PoseSequence
import numpy as np

# Create PoseSequence
poses = PoseSequence(
    data=np.random.randn(100, 33, 3).astype(np.float32),
    fps=25.0,
    format="mediapipe",
    confidence=np.random.rand(100, 33).astype(np.float32),
    metadata={"source": "video.mp4"},
)

# Save with compression
save_poses_h5(
    poses,
    "output.h5",
    metadata={"processed_by": "sltk"},
    compress=True,  # LZ4 compression if available
)

# Or use PoseSequence method
poses.save("output.h5")
```

### Sparse Frame Indexing

WiLoR/NLF outputs use sparse indexing for variable detections per frame:

```python
from sltk.io import get_frame_detections
import h5py

with h5py.File("video_wilor.h5", "r") as f:
    frame_idx = f["frame_idx"][:]
    kpts_3d = f["kpts_3d"][:]

    # Get detections for frame 100
    start, end = get_frame_detections(f, frame_num=100, frame_idx=frame_idx)

    if start >= 0:
        # Has detections
        frame_keypoints = kpts_3d[start:end]
        print(f"Frame 100 has {end - start} hand detections")
    else:
        # No detections
        print("No hands detected in frame 100")
```

---

## Format Conversion

### Between Pose Formats

```python
from sltk.data.formats import load_poses, save_poses, convert_poses

# Load from any supported format
poses = load_poses("input.npy", format="mediapipe", fps=25.0)

# Convert format
poses_wilor = convert_poses(poses, target_format="wilor")

# Save in different format
save_poses(poses, "output.h5")
```

### Supported File Extensions

| Extension | Format | Notes |
|-----------|--------|-------|
| `.h5`, `.hdf5` | HDF5 | Recommended for large files |
| `.npy` | NumPy | Simple array format |
| `.npz` | NumPy compressed | Multiple arrays |
| `.pt` | PyTorch | Tensor format |

---

## Common Patterns

### Processing Multiple Files

```python
from sltk.io import read_eaf, save_poses_h5
from pathlib import Path

eaf_dir = Path("annotations/")
output_dir = Path("processed/")
output_dir.mkdir(exist_ok=True)

for eaf_file in eaf_dir.glob("*.eaf"):
    segments = read_eaf(eaf_file)

    # Process...
    filtered = segments.filter_by_tier("Gloss")

    # Save
    output_file = output_dir / eaf_file.with_suffix(".processed.eaf").name
    filtered.to_elan(output_file)
```

### Merging Annotations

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

### Extracting Clips

```python
from sltk.io import load_poses_h5

# Load full pose sequence
poses = load_poses_h5("video.h5")

# Extract segment
start_frame = int(1.5 * poses.fps)  # 1.5 seconds
end_frame = int(3.0 * poses.fps)    # 3.0 seconds

segment_poses = poses[start_frame:end_frame]
segment_poses.save("segment.h5")
```
