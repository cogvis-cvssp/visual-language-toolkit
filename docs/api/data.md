# Data Module

Core data structures and dataset loaders for SLTK.

## Core Data Structures

### PoseSequence

Container for pose data with temporal information.

```python
from sltk.data import PoseSequence
import numpy as np

# Create from numpy array
poses = PoseSequence(
    data=np.zeros((100, 33, 3)),  # (T, num_keypoints, num_coords)
    fps=25.0,
    format="mediapipe",
    confidence=None,  # Optional (T, num_keypoints)
    metadata={},
)

# Properties
poses.num_frames      # 100
poses.num_keypoints   # 33
poses.num_coords      # 3
poses.duration        # 4.0 seconds
poses.shape           # (100, 33, 3)

# Slicing
subset = poses[10:50]     # Get frames 10-50
frame = poses[0]          # Get first frame

# Save/Load
poses.save("output.h5")
poses = PoseSequence.load("output.h5", format="mediapipe", fps=25.0)

# Convert format
poses_wilor = poses.to_format("wilor")

# Get numpy array
arr = poses.numpy()
```

### Segment

A temporal segment with optional label.

```python
from sltk.data import Segment

seg = Segment(
    start=1.5,           # Start time in seconds
    end=2.3,             # End time in seconds
    label="HELLO",       # Optional label
    confidence=0.95,     # Optional confidence
    tier="Gloss",        # ELAN tier name
    metadata={},         # Additional data
)

# Properties
seg.duration    # 0.8
seg.midpoint    # 1.9

# Methods
seg.overlaps(other_seg)           # Check overlap
seg.contains(1.8)                 # Check if time is inside
seg.intersection(other_seg)       # Get overlap region
seg.iou(other_seg)                # Intersection over union
seg.to_frames(fps=25.0)           # Convert to (start_frame, end_frame)

# Create from frames
seg = Segment.from_frames(38, 58, fps=25.0, label="HELLO")
```

### SegmentList

Collection of segments with filtering and export methods.

```python
from sltk.data import SegmentList, Segment

segments = SegmentList([
    Segment(0.0, 1.0, "HELLO", tier="Gloss"),
    Segment(1.5, 2.5, "WORLD", tier="Gloss"),
])

# Iteration
for seg in segments:
    print(seg.label)

# Indexing
first = segments[0]
subset = segments[1:5]

# Filtering
gloss_tier = segments.filter_by_tier("Gloss")
high_conf = segments.filter_by_confidence(0.9)
greetings = segments.filter_by_label(["HELLO", "HI"])
short = segments.filter_by_duration(min_duration=0.5, max_duration=2.0)

# Properties
segments.tiers          # ['Gloss']
segments.labels         # ['HELLO', 'WORLD']
segments.unique_labels  # ['HELLO', 'WORLD']
segments.total_duration # 2.0
segments.span           # (0.0, 2.5)

# Sorting
segments.sort()              # In-place sort by start time
sorted_segs = segments.sorted()  # Return new sorted list

# Export
segments.to_elan("output.eaf", video_path="video.mp4")
df = segments.to_dataframe()  # Requires pandas

# Import
segments = SegmentList.from_elan("annotations.eaf")
```

### Sample

A single sample from a dataset.

```python
from sltk.data import Sample

sample = Sample(
    id="video_001",
    video_path=Path("video.mp4"),
    poses=None,                    # PoseSequence if loaded
    segments=SegmentList([...]),   # Annotations
    glosses=["HELLO", "WORLD"],    # Gloss labels
    text="Hello world",            # Translation
    signer_id="signer_01",
    dataset="wlasl",
    split="train",
    metadata={},
)

# Check available data
sample.has_poses()
sample.has_video()
sample.has_segments()
sample.has_text()

# Get duration
sample.duration  # From poses or segments
```

---

## Datasets

### Available Datasets

| Dataset | Language | Type | Loader Class |
|---------|----------|------|--------------|
| WLASL | ASL | Isolated | `WLASLDataset` |
| ASL-Citizen | ASL | Isolated | `ASLCitizenDataset` |
| ASLDict | ASL | Isolated | `ASLDictDataset` |
| How2Sign | ASL | Continuous | `How2SignDataset` |
| BSLCP | BSL | Continuous | `BSLCPDataset` |
| BOBSL | BSL | Continuous | `BOBSLDataset` |
| Phoenix-2014T | DGS | Continuous | `Phoenix2014TDataset` |
| CSL-Daily | CSL | Continuous | `CSLDailyDataset` |
| YTSL-25 | Multi | Continuous | `YTSL25Dataset` |
| YT-ASL | ASL | Continuous | `YTASLDataset` |

### Loading Datasets

```python
from sltk.data.datasets import get_dataset, list_datasets

# List available datasets
print(list_datasets())
# ['wlasl', 'asl_citizen', 'asldict', 'how2sign', 'bslcp', 'bobsl', 'phoenix2014t', 'csl_daily', 'ytsl25', 'ytasl']

# Load by name
dataset = get_dataset("wlasl", root="/path/to/wlasl", split="train")

# Or import directly
from sltk.data.datasets import WLASLDataset

dataset = WLASLDataset(
    root="/path/to/wlasl",
    split="train",
    num_classes=100,  # WLASL100
)
```

### Dataset Interface

All datasets implement a common interface:

```python
# Basic usage
len(dataset)              # Number of samples
sample = dataset[0]       # Get sample by index
sample = dataset.get_by_id("video_001")  # Get by ID

# Iteration
for sample in dataset:
    print(sample.id)

# Information
dataset.summary()         # Dataset statistics
dataset.get_vocabulary()  # List of glosses
dataset.get_signers()     # List of signer IDs

# Filtering
samples = dataset.get_samples_by_gloss("HELLO")
samples = dataset.filter_by_signer("signer_01")
```

### Dataset with Poses

Load pre-extracted pose features:

```python
dataset = BSLCPDataset(
    root="/path/to/bslcp",
    feature_root="/path/to/features",  # Directory with .h5 files
    load_poses=True,
    pose_format="wilor",  # or "mediapipe"
)

sample = dataset[0]
if sample.has_poses():
    print(sample.poses.shape)
```

---

## Pose Formats

### Supported Formats

| Format | Keypoints | Coordinates | Description |
|--------|-----------|-------------|-------------|
| `mediapipe` | 543 total | 3D (x,y,z) | MediaPipe Holistic |
| `wilor` | 42 (hands only) | 3D | WiLoR MANO keypoints |
| `smplx` | 127 | 3D | SMPL-X body model |
| `openpose` | 25 body | 2D/3D | OpenPose format |

### MediaPipe Keypoint Layout

MediaPipe Holistic provides 543 keypoints organized into regions:

```
                        BODY (33 keypoints)
                        ┌─────────────────┐
                   0 -> │      NOSE       │
               1,2,3 -> │   L/R EYE...    │
                   9,10 │   L/R MOUTH     │
                  11,12 │   L/R SHOULDER  │ <- Important for normalization
                  13,14 │   L/R ELBOW     │
                  15,16 │   L/R WRIST     │ <- Hand attachment points
                  17-22 │   L/R HAND*     │ <- Coarse hand (use below for detail)
                  23,24 │   L/R HIP       │ <- Important for normalization
                  25-32 │   L/R LEG/FOOT  │
                        └─────────────────┘

    LEFT HAND (21 keypoints)              RIGHT HAND (21 keypoints)
    ┌───────────────────────┐            ┌───────────────────────┐
    │        0: WRIST       │            │        0: WRIST       │
    │   1-4: THUMB          │            │   1-4: THUMB          │
    │   5-8: INDEX          │            │   5-8: INDEX          │
    │  9-12: MIDDLE         │            │  9-12: MIDDLE         │
    │ 13-16: RING           │            │ 13-16: RING           │
    │ 17-20: PINKY          │            │ 17-20: PINKY          │
    └───────────────────────┘            └───────────────────────┘
    Indices: 33-53 in full array          Indices: 54-74 in full array

    FACE (468 keypoints)
    ┌───────────────────────┐
    │  Dense face mesh      │
    │  (lips, eyes, nose,   │
    │   cheeks, eyebrows)   │
    │  Indices: 75-542      │
    └───────────────────────┘
```

**Coordinate ranges:** All coordinates are normalized to [0, 1] relative to the image.

### WiLoR MANO Keypoint Layout

WiLoR extracts 3D hand meshes with 21 keypoints per hand in MANO format:

```
    MANO Hand (21 keypoints per hand, 42 total)
    ┌───────────────────────────────────┐
    │            4    8   12   16   20  │  <- Fingertips
    │            │    │    │    │    │  │
    │            3    7   11   15   19  │  <- Distal joints
    │            │    │    │    │    │  │
    │            2    6   10   14   18  │  <- Proximal joints
    │            │    │    │    │    │  │
    │            1    5    9   13   17  │  <- Knuckles (MCP)
    │             ╲   │   /    │   /    │
    │              ╲  │  /     │  /     │
    │               ╲ │ /      │ /      │
    │                 0 ─────────       │  <- Wrist
    │              (WRIST)              │
    └───────────────────────────────────┘

    Left hand: indices 0-20
    Right hand: indices 21-41
```

**Coordinate system:** Real-world 3D coordinates in meters, centered on the wrist.

### Loading Poses

```python
from sltk.data.formats import load_poses, save_poses

# Load from file
poses = load_poses("video.h5", format="wilor", fps=25.0)

# Auto-detect format from file
poses = load_poses("video.npy", fps=25.0)

# Save to file
save_poses(poses, "output.h5")
```

### Format Conversion

```python
from sltk.data.formats import convert_poses

# Convert between formats
poses_mp = load_poses("mediapipe.h5", format="mediapipe", fps=25.0)
poses_wilor = convert_poses(poses_mp, target_format="wilor")
```
