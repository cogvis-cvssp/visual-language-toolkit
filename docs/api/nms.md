# Non-Manual Signal Detection

Detect blinks, head movements, mouth activity, eyebrow raises, gaze direction, and eye squints from TEASER face data.

## Overview

The `sltk.nms` package detects non-manual signals (NMS) from FLAME face
parameters extracted by the TEASER pipeline. It provides both a Python API and a
CLI.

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
| `lips` | `LIP-ACTIVITY` | Lip activity | FLAME expression |

!!! note "Prerequisites"
    NMS detection requires a TEASER H5 file. Gaze detection additionally
    requires an NLF H5 file. To add a new detector, see
    [Extending SLTK](../extending.md).

The full set of detector names is `sltk.nms.constants.ALL_DETECTORS`; default
thresholds are in `sltk.nms.constants.THRESHOLD_DEFAULTS`.

```python
from sltk.nms.runner import detect_nms

blinks, nms_events, quality = detect_nms(
    "face_teaser.h5",
    detectors={"all"},          # or {"blink", "nod", "shake"}
    smpl_path="body_nlf.h5",    # optional: enables gaze detection
)
print(f"{len(blinks)} blinks, {len(nms_events)} NMS events, "
      f"tracking {quality.detection_rate:.0%}")
```

---

## Python API

`detect_nms` is the main entry point; `export_results` writes ELAN/JSON/CSV.

::: sltk.nms.runner
    options:
      members:
        - detect_nms
        - export_results

### Event and quality types

::: sltk.nms.models
    options:
      members:
        - BlinkEvent
        - NMSEvent
        - TrackingQuality
        - FrameState

### Exporters

::: sltk.nms.io.exporters
    options:
      members:
        - export_elan
        - export_json
        - export_csv

---

## CLI

```bash
# All NMS detectors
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

By default, thresholds are computed adaptively from each video's signal
statistics. Disable with `no_adaptive=True`, or override individual values via
the `thresholds=` dict (keys from `THRESHOLD_DEFAULTS`).

```python
blinks, events, quality = detect_nms(
    "face.h5",
    detectors={"all"},
    no_adaptive=True,
    thresholds={"nod_amplitude": 0.015, "shake_amplitude": 0.025},
)
```

For a step-by-step walkthrough, see the [NMS & ELAN Tutorial](../tutorials/nms.md).
