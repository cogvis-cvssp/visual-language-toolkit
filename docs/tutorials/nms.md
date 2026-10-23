# Non-Manual Signal Detection

This tutorial covers detecting non-manual signals (NMS) — blinks, head nods, shakes, tilts, mouth movements, eyebrow raises, gaze direction, and eye squints — from TEASER face-tracking data.

## How It Works

```
TEASER H5 file (FLAME face parameters)
    │
    ├─ Head pose (pitch/yaw/roll) ──► nod, shake, tilt detectors
    ├─ Expression coefficients ─────► mouth, eyebrow detectors
    ├─ Eyelid parameter ────────────► blink, squint detectors
    └─ NLF eye pose (optional) ─────► gaze detector
```

Each detector analyzes a specific subset of FLAME parameters and produces temporal events with start/end frames and labels.

## Prerequisites

You need a TEASER H5 file. Optionally, an NLF H5 file for gaze detection:

```python
from sltk.extraction.teaser import TeaserExtractor
from sltk.extraction.nlf import NLFExtractor

with TeaserExtractor() as ext:
    ext.load_model()
    ext.extract_from_video("video.mp4", "video_teaser.h5")

# Optional: for gaze detection
with NLFExtractor() as ext:
    ext.load_model()
    ext.extract_from_video("video.mp4", "video_nlf.h5")
```

## Quick Start

```python
from sltk.nms import get_nms_detector, NMSConfig

# Build a detector backend (cached) with its config
det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},
    smpl_path="video_nlf.h5",   # enables gaze detection
))

# Detect all NMS events
result = det.detect("video_teaser.h5")
blinks, nms_events, quality = result   # DetectionResult is tuple-unpackable

print(f"Detection rate: {quality.detection_rate:.1%}")
print(f"Blinks: {len(blinks)}")
print(f"NMS events: {len(nms_events)}")

# Export to ELAN
det.export(
    result, "video_teaser.h5",
    formats=["elan"],
    media_path="video.mp4",
)
# Creates: video_teaser_nms.eaf (in same directory as H5 file)
```

## Available Detectors

| Detector | ELAN Tier | Signal | Input Parameter |
|----------|-----------|--------|-----------------|
| `blink` | `BLINK` | Eye closures | Eyelid parameter |
| `nod` | `HEAD-NOD` | Vertical head oscillation | Head pitch (pose[0]) |
| `shake` | `HEAD-SHAKE` | Horizontal head oscillation | Head yaw (pose[1]) |
| `tilt` | `HEAD-TILT` | Side-to-side tilt | Head roll (pose[2]) |
| `mouth` | `MOUTH-MOVEMENT` | Lip/mouth movement | FLAME lip expression indices |
| `eyebrow` | `EYEBROW-RAISE` / `EYEBROW-FURROW` | Eyebrow raise or furrow | FLAME brow expression indices |
| `gaze` | `EYE-GAZE` | Gaze direction (up/down/left/right) | NLF eye pose vectors |
| `squint` | `EYE-SQUINT` | Partial eye closure | Eyelid parameter |
| `lips` | `MOUTH-MOVEMENT` | Lip-specific movement | FLAME mouth expression indices |

### Running Specific Detectors

```python
from sltk.nms import get_nms_detector, NMSConfig

# Only blinks and head movements
det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"blink", "nod", "shake", "tilt"},
))
blinks, nms_events, quality = det.detect("video_teaser.h5")

# Everything except gaze
det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}, no_gaze=True))
blinks, nms_events, quality = det.detect("video_teaser.h5")

# Blinks only (default when detectors=None)
det = get_nms_detector("teaser")
blinks, nms_events, quality = det.detect("video_teaser.h5")
```

## Output Types

### BlinkEvent

```python
for b in blinks:
    print(f"Blink at frames {b.start_frame}-{b.end_frame}")
    print(f"  Duration: {b.duration_ms:.0f}ms")
    print(f"  Prominence: {b.prominence:.3f}")
    print(f"  Confidence: {b.confidence:.3f}")
    print(f"  Peak frame: {b.peak_frame}")
```

Fields: `start_frame`, `end_frame`, `peak_frame`, `peak_value`, `prominence`, `width_ms`, `duration_ms`, `confidence`, `segment_baseline`, `data_index`.

### NMSEvent

```python
for ev in nms_events:
    print(f"{ev.tier}: {ev.label} at frames {ev.start_frame}-{ev.end_frame}")
    print(f"  Duration: {ev.duration_ms:.0f}ms, confidence: {ev.confidence:.3f}")
```

Fields: `tier`, `start_frame`, `end_frame`, `peak_frame`, `peak_value`, `duration_ms`, `confidence`, `label`.

### TrackingQuality

```python
print(f"Data frames: {quality.total_data_frames}/{quality.total_video_frames}")
print(f"Detection rate: {quality.detection_rate:.1%}")
print(f"Eyelid valid: {quality.eyelid_valid_frames} frames ({quality.eyelid_valid_rate:.1%})")
print(f"Usable time: {quality.usable_time_sec:.1f}s")
```

## Threshold Tuning

### Blink Parameters

```python
from sltk.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"blink"},
    sigma=1.5,           # Gaussian smoothing sigma
    min_distance=5,      # min frames between blinks
    min_width=1,         # min blink duration in frames
    max_width=18,        # max blink duration in frames
    min_score=0.50,      # min detection confidence for valid frames
    min_segment=2,       # min valid segment length
    yaw_limit=0.8,       # max head yaw (radians) for valid frames
))
blinks, nms_events, quality = det.detect("video_teaser.h5")
```

### NMS Thresholds

Override default thresholds for specific detectors:

```python
from sltk.nms import get_nms_detector, NMSConfig
from sltk.nms.constants import THRESHOLD_DEFAULTS

# See defaults
print(THRESHOLD_DEFAULTS)
# {'prominence': 0.040, 'nod_amplitude': 0.055, 'shake_amplitude': 0.065,
#  'tilt_threshold': 0.12, 'mouth_threshold': 0.06, 'eyebrow_threshold': 0.8,
#  'squint_threshold': 0.025, 'lip_threshold': 0.15}

# Override specific thresholds
det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},
    thresholds={
        "nod_amplitude": 0.015,      # stricter nod detection
        "mouth_threshold": 0.04,     # more sensitive mouth detection
    },
))
blinks, nms_events, quality = det.detect("video_teaser.h5")
```

### Adaptive Thresholds

By default, thresholds are adapted per-video based on signal statistics. Disable this for consistent behavior across videos:

```python
det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},
    no_adaptive=True,  # use fixed thresholds
))
blinks, nms_events, quality = det.detect("video_teaser.h5")
```

## Export Formats

The examples below reuse the `det` detector and its `result` from the
[Quick Start](#quick-start) (`result = det.detect("video_teaser.h5")`).

### ELAN (.eaf)

Creates an ELAN file with one tier per signal type, using controlled vocabularies following BSL corpus conventions:

```python
paths = det.export(
    result, "video_teaser.h5",
    formats=["elan"],
    media_path="video.mp4",
    participant_id="P01",
    output_dir="output/",
)
print(paths)  # {'elan': 'output/video_teaser_nms.eaf'}
```

The ELAN file includes controlled vocabularies (CV) for each tier:

| Tier | CV Labels |
|------|-----------|
| `BLINK` | blink |
| `HEAD-NOD` | nod, single nod |
| `HEAD-SHAKE` | shake, single shake |
| `HEAD-TILT` | tilt-left, tilt-right |
| `MOUTH-MOVEMENT` | mouth open, mouth movement, lip movement |
| `EYEBROW-RAISE` | eyebrow raise |
| `EYEBROW-FURROW` | eyebrow furrow |
| `EYE-GAZE` | gaze up, gaze down, gaze left, gaze right, ... |
| `EYE-SQUINT` | eye squint |

### JSON

```python
det.export(result, "video_teaser.h5", formats=["json"])
```

Output structure:
```json
{
  "blinks": [
    {"start_frame": 45, "end_frame": 52, "peak_frame": 48, "prominence": 0.82, "duration_ms": 280, "confidence": 0.91, ...}
  ],
  "nms_events": [
    {"tier": "HEAD-NOD", "start_frame": 100, "end_frame": 130, "label": "nod", "confidence": 0.75, "duration_ms": 1200, ...}
  ]
}
```

### All Formats at Once

```python
paths = det.export(
    result, "video_teaser.h5",
    formats=["elan", "json", "csv"],
    media_path="video.mp4",
    output_dir="output/",
)
# {'elan': 'output/video_teaser_nms.eaf',
#  'json': 'output/video_teaser_nms.json',
#  'csv':  'output/video_teaser_nms.csv'}
```

## Adding NMS to an Existing ELAN File

Instead of creating a separate NMS ELAN file, add NMS tiers to an ELAN file that already has segmentation or gloss tiers:

```python
from sltk.io.elan_roundtrip import ElanDocument
from sltk.nms import get_nms_detector, NMSConfig

det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
blinks, nms_events, quality = det.detect("video_teaser.h5")

# Open existing ELAN file
doc = ElanDocument.open("video_segments.eaf")
fps = 25.0

# Add a tier for each detected NMS type, skipping any the file already has.
# Possible tiers: BLINK, HEAD-NOD, HEAD-SHAKE, HEAD-TILT, MOUTH-MOVEMENT,
# EYEBROW-RAISE, EYEBROW-FURROW, EYE-GAZE, EYE-SQUINT (see "Available Detectors" above)
existing = {t.name for t in doc.get_tiers()}
for tier_name in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
    if tier_name not in existing:
        doc.add_tier(tier_name)

for b in blinks:
    doc.add_segment("BLINK", b.start_frame / fps, (b.end_frame + 1) / fps, "blink")

for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / fps, (ev.end_frame + 1) / fps, ev.label)

doc.save()  # preserves all original tiers and XML structure
```

## Batch Processing

```python
from pathlib import Path
from sltk.nms import get_nms_detector, NMSConfig

teaser_dir = Path("poses/")
output_dir = Path("nms/")
output_dir.mkdir(exist_ok=True)

for h5_file in sorted(teaser_dir.glob("*_teaser.h5")):
    stem = h5_file.stem.replace("_teaser", "")
    nlf_file = teaser_dir / f"{stem}_nlf.h5"

    det = get_nms_detector("teaser", config=NMSConfig(
        detectors={"all"},
        smpl_path=str(nlf_file) if nlf_file.exists() else None,
    ))
    result = det.detect(str(h5_file))
    blinks, nms_events, quality = result

    det.export(
        result, str(h5_file),
        formats=["elan", "json"],
        output_dir=str(output_dir),
        media_path=f"videos/{stem}.mp4",
    )

    print(f"{stem}: {len(blinks)} blinks, {len(nms_events)} NMS events "
          f"(detection rate: {quality.detection_rate:.1%})")
```

## Next Steps

- [Full pipeline](full_pipeline.md) — combine NMS with segmentation and spotting into one ELAN file
- [ELAN tutorial](elan.md) — reading, modifying, and merging ELAN files
- [Extraction tutorial](extraction.md) — producing TEASER and NLF H5 files
