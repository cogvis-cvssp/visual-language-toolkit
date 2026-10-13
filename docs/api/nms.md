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
| `eyebrow` | `EYEBROW-RAISE` / `EYEBROW-FURROW` | Eyebrow raise or furrow | FLAME expression |
| `gaze` | `EYE-GAZE` | Gaze direction | NLF SMPL-X eye pose |
| `squint` | `EYE-SQUINT` | Partial eye closure | TEASER eyelid params |
| `lips` | `MOUTH-MOVEMENT` | Lip activity (only when `mouth` is not also run) | FLAME expression |

!!! note "Prerequisites"
    NMS detection requires a TEASER H5 file. Gaze detection additionally
    requires an NLF H5 file. To add a new detector, see
    [Extending SLTK](../extending.md).

The full set of detector names is `sltk.nms.constants.ALL_DETECTORS`; default
thresholds are in `sltk.nms.constants.THRESHOLD_DEFAULTS`.

```python
from sltk.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},          # or {"blink", "nod", "shake"}
    smpl_path="body_nlf.h5",    # optional: enables gaze detection
))
result = det.detect("face_teaser.h5")
blinks, nms_events, quality = result   # DetectionResult is tuple-unpackable
print(f"{len(blinks)} blinks, {len(nms_events)} NMS events, "
      f"tracking {quality.detection_rate:.0%}")
det.export(result, "face_teaser.h5", output_dir="out/", formats=["elan"])
```

---

## Backends, base class & registry

NMS detectors mirror the extraction pattern: a `BaseNMSDetector` ABC + an
`NMSConfig`, registered by name and resolved through a cached
`get_nms_detector(name, config=...)`. The default backend is `"teaser"`
(`NonManualSignalDetector`). `detect()` returns a `DetectionResult`. (The
per-*signal* detectors — blink/nod/mouth/… — have their own
`@register_detector` registry in `sltk.nms.detectors.registry`; the `teaser`
backend uses it internally.)

::: sltk.nms.base
    options:
      members:
        - BaseNMSDetector
        - NMSConfig
        - DetectionResult

::: sltk.nms.cache
    options:
      members:
        - get_nms_detector

::: sltk.nms.registry
    options:
      members:
        - register_nms_detector
        - get_nms_detector_class
        - list_nms_detectors

::: sltk.nms.teaser_detector
    options:
      members:
        - NonManualSignalDetector
        - TeaserNMSConfig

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
from sltk.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},
    no_adaptive=True,
    thresholds={"nod_amplitude": 0.015, "shake_amplitude": 0.025},
))
blinks, events, quality = det.detect("face.h5")
```

For a step-by-step walkthrough, see the [NMS & ELAN Tutorial](../tutorials/nms.md).
