# Non-Manual Signal Detection

Detect blinks, head movements, mouth activity, eyebrow raises, gaze direction, and eye squints from TEASER face data.

## Overview

The `sltk.nms` package detects non-manual signals (NMS) from FLAME face parameters extracted by the TEASER pipeline. It provides both a Python API and CLI.

| Detector | ELAN Tier | Signal | Source Data |
|----------|-----------|--------|-------------|
| `blink` | `BLINK` | Eye closures | TEASER eyelid params |
| `nod` | `HEAD-NOD` | Vertical head oscillation | TEASER head pitch |
| `shake` | `HEAD-SHAKE` | Horizontal head oscillation | TEASER head yaw |
| `tilt` | `HEAD-TILT` | Side-to-side head tilt | TEASER head roll |
| `mouth` | `MOUTH-MOVEMENT` | Lip/mouth activity | FLAME expression |
| `eyebrow` | `EYEBROW-RAISE` | Eyebrow raise or furrow | FLAME expression |
| `gaze` | `EYE-GAZE` | Gaze direction | NLF SMPL-X eye pose |
| `squint` | `EYE-SQUINT` | Partial eye closure | TEASER eyelid params |

!!! note "Prerequisites"
    NMS detection requires a TEASER H5 file. Gaze detection additionally requires an NLF H5 file.

---

## Python API

### `detect_nms`

Main entry point for programmatic NMS detection:

```python
from sltk.nms.runner import detect_nms

blinks, nms_events, quality = detect_nms(
    "face_teaser.h5",
    detectors={"all"},                    # or {"blink", "nod", "shake"}
    smpl_path="body_nlf.h5",             # optional: enables gaze detection
)

print(f"{len(blinks)} blinks detected")
print(f"{len(nms_events)} NMS events detected")
print(f"Tracking quality: {quality.detection_rate:.0%}")
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `h5_path` | `str` | — | Path to TEASER HDF5 file |
| `detectors` | `set[str]` | `None` (blink only) | Detector names: `{"all"}` or subset |
| `person` | `str` | `"0"` | Person group in HDF5 |
| `no_adaptive` | `bool` | `False` | Disable adaptive thresholds |
| `smpl_path` | `str` | `None` | NLF H5 file for gaze detection |
| `video_path` | `str` | `None` | Source video path (for ELAN export) |
| `thresholds` | `dict` | `None` | Per-detector threshold overrides |

**Blink-specific parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `prominence` | Auto | Peak prominence threshold |
| `sigma` | `1.5` | Gaussian smoothing sigma |
| `min_distance` | `5` | Min frames between blinks |
| `min_width` | `1` | Min blink duration (frames) |
| `max_width` | `18` | Max blink duration (frames) |
| `min_score` | `0.50` | Min detection confidence for validity |
| `yaw_limit` | `0.8` | Max head yaw (radians) for valid frames |

### Return Values

```python
blinks, nms_events, quality = detect_nms(...)
```

| Return | Type | Description |
|--------|------|-------------|
| `blinks` | `list[BlinkEvent]` | Detected blink events |
| `nms_events` | `list[NMSEvent]` | All other NMS events |
| `quality` | `TrackingQuality` | Face tracking quality metrics |

### Event Types

```python
from sltk.nms.models import BlinkEvent, NMSEvent

# BlinkEvent
blink = blinks[0]
print(f"Frame {blink.start_frame}-{blink.end_frame}, "
      f"score={blink.score:.2f}, "
      f"duration={blink.duration_frames} frames")

# NMSEvent
event = nms_events[0]
print(f"Tier: {event.tier}, Label: {event.label}, "
      f"Frame {event.start_frame}-{event.end_frame}")
```

---

## Export

### ELAN Export

```python
from sltk.nms.io.exporters import export_elan

export_elan(
    blinks, nms_events,
    output_path="nms_output.eaf",
    video_path="video.mp4",
    fps=25.0,
)
```

### JSON Export

```python
from sltk.nms.io.exporters import export_json

export_json(blinks, nms_events, quality, output_path="nms_output.json")
```

### CSV Export

```python
from sltk.nms.io.exporters import export_csv

export_csv(blinks, nms_events, output_path="nms_output.csv")
```

---

## CLI

```bash
# Detect all NMS
sltk nms face_teaser.h5 -o nms_output/ --detectors all

# Blinks only (default)
sltk nms face_teaser.h5 -o nms_output/

# Specific detectors
sltk nms face_teaser.h5 -o nms_output/ --detectors blink nod shake

# With gaze detection (requires NLF file)
sltk nms face_teaser.h5 -o nms_output/ --detectors all --smpl body_nlf.h5
```

---

## Adaptive Thresholds

By default, thresholds are computed adaptively based on the signal statistics of each video. This accounts for variation in signer behavior and recording conditions.

```python
# Disable adaptive thresholds (use fixed defaults)
blinks, events, quality = detect_nms("face.h5", detectors={"all"}, no_adaptive=True)

# Override specific thresholds
blinks, events, quality = detect_nms(
    "face.h5",
    detectors={"all"},
    thresholds={"nod_threshold": 0.15, "shake_threshold": 0.12},
)
```

---

## Tracking Quality

The `TrackingQuality` object reports face tracking reliability:

```python
quality = detect_nms("face.h5")[2]
print(f"Detection rate: {quality.detection_rate:.0%}")  # % of frames with face
print(f"Valid frames: {quality.valid_frames}")
print(f"Total frames: {quality.total_frames}")
```

Low detection rates (< 70%) indicate poor face tracking and unreliable NMS results.

---

## Tutorial

For a step-by-step walkthrough, see the [NMS & ELAN Tutorial](../tutorials/nms.md).
