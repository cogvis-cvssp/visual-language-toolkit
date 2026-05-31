# I/O Module

File I/O for ELAN annotations, detection/pose HDF5 files, unified annotations,
and annotation-format converters.

## Overview

```python
from sltk.io import read_eaf, write_eaf, load_detections, load_poses_h5
```

- **ELAN** (`sltk.io.elan`) — read/write `.eaf` annotation files to/from
  `SegmentList`. An XML-preserving round-trip document lives in
  `sltk.io.elan_roundtrip.ElanDocument`.
- **Unified detection schema** (`sltk.io.detections`) — the canonical, dense
  HDF5 layout every extractor writes (`schema_version = 2`). Read *any*
  extractor's output with one call, `load_detections(path)` → a
  [`DetectionSequence`](#unified-detection-schema). This is the recommended way
  to consume extractor output.
- **HDF5 pose files** (`sltk.io.h5`) — the lower-level `PoseSequence`
  reader/writer (`load_poses_h5` / `save_poses_h5`) and the feature helper
  `load_h5_features` used by the segmenter.
- **Unified annotations** (`sltk.io.annotations`) — the dataset-agnostic JSON
  annotation format and manifest helpers, plus the canonical tier-name
  constants (`TIER_GLOSS`, `TIER_MOUTHING`, …).
- **Converters** (`sltk.io.converters`) — register/convert third-party
  annotation formats to unified JSON via `@register_converter`
  (see [Extending SLTK](../extending.md)).
- **Safe writes** (`sltk.io.safe_write`) — atomic writes, versioning, and
  backups for `.eaf` files.

```python
# ELAN round-trip
from sltk.io import read_eaf, write_eaf
segments = read_eaf("input.eaf")
gloss_only = segments.filter_by_tier("Gloss")
write_eaf(gloss_only, "output.eaf", video_path="source.mp4")
```

---

## ELAN

::: sltk.io.elan
    options:
      members:
        - read_eaf
        - write_eaf
        - get_eaf_metadata
        - get_eaf_tiers
        - add_tier_to_eaf
        - merge_tiers

---

## Unified Detection Schema

Every extractor (MediaPipe, WiLoR, NLF, TEASER) writes the **same canonical,
dense HDF5 layout** — `schema_version = 2`. Instead of learning a different
on-disk shape per backend, you read all of them with one function,
`load_detections(path)`, which returns a `DetectionSequence`.

**The dense layout.** Every array's first two axes are
`(num_frames, num_detections)` — frame first, then the detection *slot*.
`num_detections` (`D`) is one fixed value per file: the maximum detections in
any frame (`2` for both hands, `1` for a single body or face). Frames with
fewer detections leave their trailing slots zero-filled, and a boolean `valid`
mask `(T, D)` records which slots are real.

```
keypoints_2d    (T, D, K, 2)  float32   optional
keypoints_3d    (T, D, K, 3)  float32   optional
keypoint_scores (T, D, K)     float32   optional, per-keypoint confidence
boxes           (T, D, 4)     float32   xyxy, optional
box_scores      (T, D)        float32   per-detection confidence, optional
valid           (T, D)        bool      real (True) vs zero-padded (False)
handedness      (T, D)        int8      0=left, 1=right, -1=n/a  (hand models)
person_id       (T, D)        int32     track / person id        (body models)
params/<name>   (T, D, ...)   float32   model params (mano/ smplx/ flame/ …)
```

`load_detections` **also reads the older per-extractor layouts** (WiLoR/NLF
`img_idx`, TEASER/MediaPipe `frame_idx`) and densifies them on the fly, so
existing files keep working unchanged.

```python
from sltk.io import load_detections

det = load_detections("recording_wilor.h5")   # same call for ANY extractor
print(det.num_frames, det.num_detections, det.keypoint_format)  # e.g. 300 2 mano_21

# Index by frame -> the real Detection objects in that frame (padding skipped)
for d in det[100]:
    print(d.slot, d.handedness, d.keypoints_3d.shape)   # 0 1 (21, 3)

# Or work with the raw dense arrays directly
det.keypoints_3d        # (T, D, K, 3) ndarray
det.valid               # (T, D) bool mask
det.counts              # (T,) number of real detections per frame

# Flatten the detection axis for legacy (T, N, C) consumers
poses = det.to_pose_sequence()          # WiLoR both-hands -> PoseSequence (T, 42, 3)
```

Write the canonical schema with `save_detections(...)`, or build a sequence
in memory and call `.save()`:

```python
from sltk.io import save_detections, DetectionSequence

# From an extractor's results dict (legacy-keyed flat arrays + model params):
seq = DetectionSequence.from_extractor_results(results, attrs={"fps": 25.0})
seq.save("out_wilor.h5")
```

For code that still expects the old flat per-detection H5 (e.g. an external
script), `open_legacy_h5(path)` yields an h5py-like handle that serves *either*
a legacy or a canonical file through the old layout.

::: sltk.io.detections
    options:
      members:
        - load_detections
        - save_detections
        - DetectionSequence
        - Detection
        - open_legacy_h5

---

## HDF5 Pose Files

Lower-level `PoseSequence` read/write. Most code should prefer
[`load_detections`](#unified-detection-schema) above; these helpers remain for
direct `PoseSequence` round-trips and for the segmenter's feature loader
(`load_h5_features`).

::: sltk.io.h5
    options:
      members:
        - load_poses_h5
        - save_poses_h5
        - load_h5_features
        - get_h5_metadata
        - get_frame_detections

---

## Unified Annotations

::: sltk.io.annotations
    options:
      members:
        - read_unified_annotation
        - write_unified_annotation
        - validate_annotation
        - read_manifest
        - write_manifest
        - generate_manifest
        - list_samples

---

## Converters

::: sltk.io.converters
    options:
      members:
        - register_converter
        - get_converter
        - list_converters
        - convert_dataset
        - convert_elan

---

## Safe Writes

::: sltk.io.safe_write
    options:
      members:
        - atomic_write
        - safe_write_eaf
        - safe_add_tier_to_eaf
        - versioned_save
        - backup_file
        - file_lock
