# I/O Module

File I/O for ELAN annotations, HDF5 pose files, unified annotations, and
annotation-format converters.

## Overview

```python
from sltk.io import read_eaf, write_eaf, load_poses_h5, save_poses_h5
```

- **ELAN** (`sltk.io.elan`) — read/write `.eaf` annotation files to/from
  `SegmentList`. An XML-preserving round-trip document lives in
  `sltk.io.elan_roundtrip.ElanDocument`.
- **HDF5** (`sltk.io.h5`) — read/write pose `PoseSequence` data. WiLoR/NLF
  outputs use sparse, frame-indexed storage; see the
  [Architecture](../architecture.md) page for the per-extractor schema.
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

## HDF5 Pose Files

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
