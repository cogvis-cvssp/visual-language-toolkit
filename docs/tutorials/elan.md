# Working with ELAN Files

This tutorial covers reading, writing, and building multi-tier ELAN annotation files with SLTK. The focus is on generating ELAN files from pipeline outputs (segmentation, spotting, NMS) and combining them into rich annotation files.

## Creating a New ELAN File

Use `ElanDocument.new()` to create a fresh ELAN file with a linked video:

```python
from sltk.io.elan_roundtrip import ElanDocument

doc = ElanDocument.new(video_path="video.mp4")

# Add tiers (name and optional linguistic type)
doc.add_tier("Gloss")
doc.add_tier("Translation")

# Add annotations (tier name, start seconds, end seconds, label)
doc.add_segment("Gloss", 0.0, 1.5, "HELLO")
doc.add_segment("Gloss", 1.5, 3.0, "WORLD")
doc.add_segment("Translation", 0.0, 3.0, "Hello world")

doc.save("output.eaf")
```

`add_tier()` takes a name and an optional `linguistic_type` (defaults to `"default-lt"`).

`add_segment()` returns the annotation ID string.

## Building a Multi-Tier ELAN from Pipeline Results

This is the core use case: combining segmentation, spotting, and NMS results into a single ELAN file.

```python
from sltk.io.elan_roundtrip import ElanDocument

doc = ElanDocument.new(video_path="video.mp4")
fps = 25.0

# ── Segmentation tier ──────────────────────────────────────────
doc.add_tier("Segmentation")
segments = [(12, 45), (50, 82), (90, 120)]  # from extract_segments()
for start_frame, end_frame in segments:
    doc.add_segment("Segmentation", start_frame / fps, (end_frame + 1) / fps, "SIGN")

# ── Spotted gloss tiers ────────────────────────────────────────
doc.add_tier("Gloss-Rank1")
doc.add_tier("Gloss-Rank2")
doc.add_tier("Gloss-Score1")

# spotted_result comes from get_spotter("signrep").spot()
for seg in spotted_result.segments:
    start_sec = seg.start_ms / 1000
    end_sec = seg.end_ms / 1000
    if len(seg.top_glosses) >= 1:
        doc.add_segment("Gloss-Rank1", start_sec, end_sec, seg.top_glosses[0]["gloss"])
        doc.add_segment("Gloss-Score1", start_sec, end_sec, f"{seg.top_glosses[0]['similarity']:.3f}")
    if len(seg.top_glosses) >= 2:
        doc.add_segment("Gloss-Rank2", start_sec, end_sec, seg.top_glosses[1]["gloss"])

# ── NMS tiers ──────────────────────────────────────────────────
# Create one tier per NMS type that was actually detected.
# Possible tiers: BLINK, HEAD-NOD, HEAD-SHAKE, HEAD-TILT, MOUTH-MOVEMENT,
# EYEBROW-RAISE, EYEBROW-FURROW, EYE-GAZE, EYE-SQUINT (see "Available Detectors" in the NMS tutorial)
for tier_name in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
    doc.add_tier(tier_name)

# blinks and nms_events come from get_nms_detector("teaser").detect()
# BlinkEvent has start_frame/end_frame (convert to seconds)
for b in blinks:
    doc.add_segment("BLINK", b.start_frame / fps, (b.end_frame + 1) / fps, "blink")

# NMSEvent has start_frame/end_frame and tier/label
for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / fps, (ev.end_frame + 1) / fps, ev.label)

doc.save("video_full.eaf")
```

To add an `Index` tier (`index` / `lexical` per segment), either run
`sltk index ... --eaf-out video_full.eaf`, which updates the file in place, or
add it from Python with `get_index_detector().predict_segments()`. See
[Index Detection](indexing.md).

## Reading ELAN Files

### Simple Read

```python
from sltk.io import read_eaf

segments = read_eaf("annotations.eaf")
print(f"Loaded {len(segments)} segments from tiers: {segments.tiers}")

for seg in segments:
    print(f"  {seg.start:.2f}s - {seg.end:.2f}s: {seg.label} ({seg.tier})")
```

### Filter by Tier

```python
gloss_segments = read_eaf("annotations.eaf", tiers=["Gloss"])

# Or filter after loading
all_segments = read_eaf("annotations.eaf")
gloss_only = all_segments.filter_by_tier("Gloss")
```

### Using ElanDocument (XML-preserving)

`ElanDocument` preserves the full XML structure (controlled vocabularies, linguistic types, referencing annotations) through read-modify-write cycles:

```python
from sltk.io.elan_roundtrip import ElanDocument

doc = ElanDocument.open("annotations.eaf")

# Inspect tiers — returns list of TierInfo(name, linguistic_type, participant, annotator, segment_count)
for tier in doc.get_tiers():
    print(f"{tier.name}: {tier.segment_count} segments (type: {tier.linguistic_type})")

# Read segments — returns list of SegmentInfo(annotation_id, tier, start, end, label)
for seg in doc.get_segments():
    print(f"  [{seg.annotation_id}] {seg.start:.2f}s - {seg.end:.2f}s: {seg.label}")
```

## Modifying Existing ELAN Files

### Add Tiers to Existing File

```python
doc = ElanDocument.open("manual_annotations.eaf")

# Add automatic segmentation alongside manual annotations
doc.add_tier("AutoSegmentation")
for start_frame, end_frame in auto_segments:
    doc.add_segment("AutoSegmentation", start_frame / fps, (end_frame + 1) / fps, "SIGN")

doc.save()  # overwrites in place, preserving all original XML
```

### Save to New Path

```python
doc = ElanDocument.open("original.eaf")
# ... add modifications ...
doc.save("modified.eaf")  # saves to new path, original untouched
```

## Writing with Simple API

For quick export without XML-preservation:

```python
from sltk.io import write_eaf
from sltk.data import Segment, SegmentList

segments = SegmentList([
    Segment(start=0.0, end=1.5, label="HELLO", tier="Gloss"),
    Segment(start=1.5, end=3.0, label="WORLD", tier="Gloss"),
    Segment(start=0.0, end=3.0, label="greeting", tier="Translation"),
])

write_eaf(segments, "output.eaf", video_path="video.mp4")
```

## Batch Processing

### Process Multiple Files

```python
from pathlib import Path
from sltk.io import read_eaf

eaf_dir = Path("annotations/")
for eaf_file in sorted(eaf_dir.glob("*.eaf")):
    segments = read_eaf(eaf_file)
    gloss = segments.filter_by_tier("Gloss")
    print(f"{eaf_file.name}: {len(gloss)} glosses")
```

### Merge ELAN Files

Combine annotations from multiple ELAN files:

```python
from sltk.io.elan_roundtrip import ElanDocument

# Start from the manual annotation file
doc = ElanDocument.open("manual.eaf")

# Add segmentation results from another file
seg_doc = ElanDocument.open("auto_segments.eaf")
doc.add_tier("AutoSegmentation")
for seg in seg_doc.get_segments():
    doc.add_segment("AutoSegmentation", seg.start, seg.end, seg.label)

# Add NMS results from yet another file
nms_doc = ElanDocument.open("video_teaser_nms.eaf")
for tier in nms_doc.get_tiers():
    doc.add_tier(tier.name)
    for seg in nms_doc.get_segments([tier.name]):
        doc.add_segment(tier.name, seg.start, seg.end, seg.label)

doc.save("merged.eaf")
```

### Export to CSV

```python
import csv
from sltk.io import read_eaf
from pathlib import Path

with open("corpus.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "tier", "start", "end", "duration", "label"])

    for eaf_file in Path("annotations/").glob("*.eaf"):
        segments = read_eaf(eaf_file)
        for seg in segments:
            writer.writerow([
                eaf_file.stem, seg.tier,
                f"{seg.start:.3f}", f"{seg.end:.3f}",
                f"{seg.duration:.3f}", seg.label,
            ])
```

## Aligning Poses with ELAN Segments

Extract pose data for specific annotated segments:

```python
from sltk.io import read_eaf
from sltk.io.h5 import load_poses_h5

segments = read_eaf("annotations.eaf", tiers=["Gloss"])
poses = load_poses_h5("video_wilor.h5")

for seg in segments:
    start_frame = int(seg.start * poses.fps)
    end_frame = int(seg.end * poses.fps)
    segment_poses = poses.data[start_frame:end_frame]
    print(f"{seg.label}: {segment_poses.shape[0]} frames")
```

## CLI Commands

```bash
# ELAN to JSON
sltk from-elan annotations.eaf --output segments.json --tier Gloss

# JSON to ELAN
sltk to-elan segments.json --output output.eaf --video video.mp4
```

## Next Steps

- [Full pipeline](full_pipeline.md) — generate multi-tier ELAN files from scratch
- [Segmentation](segmentation.md) — produce sign boundary annotations
- [NMS detection](nms.md) — produce non-manual signal annotations
- [Gloss spotting](similarity.md) — match segments to dictionary entries
- [Index detection](indexing.md) — produce an `Index` tier (index vs lexical signs)
