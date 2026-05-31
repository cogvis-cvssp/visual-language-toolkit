# Data Module

Core data structures and dataset loaders for SLTK.

These are the canonical formats used throughout the toolkit: all loaders convert
*to* them and all tools expect them. The signatures below are generated from the
source docstrings.

## Core Data Structures

```python
from sltk.data import PoseSequence, Segment, SegmentList, Sample
```

`PoseSequence` holds pose data as `(T, N, C)` (frames × keypoints × coords);
`Segment` / `SegmentList` hold labelled temporal intervals (used for ELAN tiers
and gloss annotations); `Sample` is the unified per-datapoint container returned
by dataset loaders.

::: sltk.data.core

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

```python
from sltk.data.datasets import get_dataset, list_datasets, WLASLDataset

print(list_datasets())
dataset = get_dataset("wlasl", root="/path/to/wlasl", split="train")

# Or import the loader directly
dataset = WLASLDataset(root="/path/to/wlasl", split="train", num_classes=100)
```

All loaders subclass `BaseDataset` and share a common interface (`len(dataset)`,
`dataset[i]`, `dataset.get_by_id(...)`, iteration, `dataset.summary()`). Pass
`feature_root=` + `load_poses=True` + `pose_format="wilor"` to attach
pre-extracted poses to each `Sample`.

::: sltk.data.datasets.base

---

## Pose Formats

New formats are registered with the `@register_format` decorator (see the
[Extending SLTK](../extending.md) guide).

### Supported Formats

| Format | Keypoints | Coordinates | Description |
|--------|-----------|-------------|-------------|
| `mediapipe` | 543 total | 3D (x,y,z) | MediaPipe Holistic |
| `wilor` | 42 (hands only) | 3D | WiLoR MANO keypoints |
| `smplx` | 55 | 3D | SMPL-X / NLF body model |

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

### Format API

::: sltk.data.formats
    options:
      members:
        - load_poses
        - save_poses
        - convert_poses
        - list_formats
        - register_format
