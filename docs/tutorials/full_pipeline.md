# End-to-End Pipeline: Video to Multi-Tier ELAN

This tutorial walks through the complete VLT pipeline, taking a raw sign language video and producing an ELAN annotation file with multiple tiers: sign boundaries, spotted glosses, and non-manual signals.

## What You'll Build

Starting from a single video, you'll produce an ELAN file with these tiers:

| Tier | Source | Content |
|------|--------|---------|
| `Segmentation` | WiLoR + Transformer | Sign boundary regions |
| `Gloss-Rank1` | SignRep + dictionary | Best-matching gloss per segment |
| `BLINK` | TEASER | Eye closures |
| `HEAD-NOD` | TEASER | Vertical head oscillation |
| `HEAD-SHAKE` | TEASER | Horizontal head oscillation |
| `HEAD-TILT` | TEASER | Side-to-side tilt |
| `MOUTH-MOVEMENT` | TEASER (FLAME) | Lip/mouth movement |
| `EYEBROW-RAISE` | TEASER (FLAME) | Eyebrow raise |
| `EYEBROW-FURROW` | TEASER (FLAME) | Eyebrow furrow |
| `EYE-GAZE` | NLF + TEASER | Gaze direction |
| `EYE-SQUINT` | TEASER | Partial eye closure |

## Prerequisites

```bash
pip install "visual-language-toolkit[wilor,nlf,teaser]==1.0.0b1"
```

A GPU (CUDA, or Apple MPS with `VLT_ENABLE_MPS=1`) makes the extraction models much faster, but they also run on CPU. Model weights are downloaded from HuggingFace Hub on first use (with confirmation prompt). Set `VLT_AUTO_DOWNLOAD=1` to skip prompts.

## Step 1: Extract Poses

Run the extractors on your video. Each produces an H5 file.

```python
from pathlib import Path
import torch

VIDEO = "data/recording.mp4"
OUTPUT = Path("data/features/")
OUTPUT.mkdir(parents=True, exist_ok=True)
stem = Path(VIDEO).stem

# ── WiLoR: 3D hand keypoints + MANO rotation matrices ──────────
from vlt.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()
    wilor_result = ext.extract_from_video(VIDEO, str(OUTPUT / f"{stem}_wilor.h5"))
    print(f"WiLoR: {wilor_result.num_frames} frames, {wilor_result.num_detections} hand detections")

torch.cuda.empty_cache()

# ── NLF: Full-body SMPL-X (55 joints) ──────────────────────────
from vlt.extraction.nlf import NLFExtractor

with NLFExtractor() as ext:
    ext.load_model()
    nlf_result = ext.extract_from_video(VIDEO, str(OUTPUT / f"{stem}_nlf.h5"))
    print(f"NLF: {nlf_result.num_frames} frames")

torch.cuda.empty_cache()

# ── TEASER: FLAME face parameters ──────────────────────────────
from vlt.extraction.teaser import TeaserExtractor

with TeaserExtractor() as ext:
    ext.load_model()
    teaser_result = ext.extract_from_video(VIDEO, str(OUTPUT / f"{stem}_teaser.h5"))
    print(f"TEASER: {teaser_result.num_frames} frames")
```

After this step you have three H5 files:
- `recording_wilor.h5` — 21 keypoints per hand + MANO parameters
- `recording_nlf.h5` — 55 SMPL-X joints + body parameters
- `recording_teaser.h5` — FLAME face parameters (jaw, expression, shape, eyelid, head pose)

## Step 2: Segment Signs

The segmenter uses WiLoR hand features (192-dim MANO axis-angle representation) to predict per-frame BIO labels.

```python
from vlt.segmentation import get_segmenter
from vlt.segmentation.postprocess import extract_segments

wilor_h5 = str(OUTPUT / f"{stem}_wilor.h5")

# Build the segmenter (cached; auto-downloads checkpoint on first call)
seg = get_segmenter("transformer")

# Load WiLoR H5 → 192-dim feature vectors
features = seg.load_features(wilor_h5)
print(f"Segmenter input: {features.shape}")  # (T, 192)

# Run the Transformer model
labels = seg.predict(features)  # (T,) with values 0=OUT, 1=IN, 2=BEGIN

# Extract segment boundaries as (start_frame, end_frame) tuples
segments = extract_segments(labels)
print(f"Found {len(segments)} sign segments")
```

## Step 3: Spot Glosses

Match each detected segment against a dictionary of known signs using SignRep visual features.

```python
from vlt.embedding import get_spotter

spotter = get_spotter("signrep")            # cached; loads the embedder once

# Extract dense 768-dim features across the whole video
continuous = spotter.extract_continuous(VIDEO, stride=4)
print(f"SignRep features: {continuous.features.shape}")  # (num_windows, 768)

# Load dictionary (folder of .npz files, one per gloss)
dictionary = spotter.load_dictionary(
    ["/data/dictionaries/bsldict/signrep/"],
    feature_key="best_latent",
)

# Match segments to dictionary
fps = wilor_result.fps
spotted = spotter.spot(
    features=continuous,
    segments=[
        {"segment_id": i, "start_frame": s, "end_frame": e}
        for i, (s, e) in enumerate(segments)
    ],
    dictionary=dictionary,
    top_k=5,
    segment_pooling="max",
)

# Preview results
for seg in spotted.segments[:5]:
    print(f"\nSegment {seg.start_ms}ms - {seg.end_ms}ms:")
    for gl in seg.top_glosses[:3]:
        print(f"  {gl['rank']}. {gl['gloss']} ({gl['similarity']:.3f})")
```

If you don't have a dictionary yet, see [Building a Dictionary](#building-a-dictionary) below.

## Step 4: Detect Non-Manual Signals

Use TEASER face data to detect blinks, head movements, mouth movements, eyebrow raises, and gaze direction.

```python
from vlt.nms import get_nms_detector, NMSConfig

teaser_h5 = str(OUTPUT / f"{stem}_teaser.h5")
nlf_h5 = str(OUTPUT / f"{stem}_nlf.h5")

det = get_nms_detector("teaser", config=NMSConfig(
    detectors={"all"},        # all: blink, nod, shake, tilt, mouth, eyebrow, gaze, squint, lips
    smpl_path=nlf_h5,         # enables gaze detection using NLF eye parameters
))
blinks, nms_events, quality = det.detect(teaser_h5)

print(f"Tracking quality: {quality.detection_rate:.1%} detection rate")
print(f"Blinks: {len(blinks)}")
print(f"NMS events: {len(nms_events)}")

# Count by type
from collections import Counter
tier_counts = Counter(e.tier for e in nms_events)
for tier, count in tier_counts.most_common():
    print(f"  {tier}: {count}")
```

## Step 5: Assemble Multi-Tier ELAN File

Now combine all results into a single ELAN file with multiple annotation tiers.

```python
from vlt.io.elan_roundtrip import ElanDocument

doc = ElanDocument.new(video_path=VIDEO)

# ── Segmentation tier ──────────────────────────────────────────
doc.add_tier("Segmentation")
for start_frame, end_frame in segments:
    doc.add_segment("Segmentation", start_frame / fps, (end_frame + 1) / fps, "SIGN")

# ── Spotted gloss tiers ────────────────────────────────────────
doc.add_tier("Gloss-Rank1")
doc.add_tier("Gloss-Score1")
for seg in spotted.segments:
    if seg.top_glosses:
        best = seg.top_glosses[0]
        start_sec = seg.start_ms / 1000
        end_sec = seg.end_ms / 1000
        doc.add_segment("Gloss-Rank1", start_sec, end_sec, best["gloss"])
        doc.add_segment("Gloss-Score1", start_sec, end_sec, f"{best['similarity']:.3f}")

# ── NMS tiers ──────────────────────────────────────────────────
# Create one tier per NMS type that was actually detected.
# Possible tiers: BLINK, HEAD-NOD, HEAD-SHAKE, HEAD-TILT, MOUTH-MOVEMENT,
# EYEBROW-RAISE, EYEBROW-FURROW, EYE-GAZE, EYE-SQUINT (see "Available Detectors" in the NMS tutorial)
for tier_name in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
    doc.add_tier(tier_name)

# Add blink annotations (convert frames to seconds)
for b in blinks:
    doc.add_segment("BLINK", b.start_frame / fps, (b.end_frame + 1) / fps, "blink")

# Add other NMS annotations
for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / fps, (ev.end_frame + 1) / fps, ev.label)

# Save
output_eaf = f"data/{stem}_full.eaf"
doc.save(output_eaf)
print(f"\nSaved multi-tier ELAN file: {output_eaf}")
print(f"Tiers: {[t.name for t in doc.get_tiers()]}")
```

## Optional: Add an Index Tier

The NLF and WiLoR files from Step 1 are also the input to index detection,
which labels each segment from Step 2 as *index* (pointing) or *lexical*. It
needs `pip install "visual-language-toolkit[indexing]==1.0.0b1"` (torch >= 2.9) and is not part of
`vlt pipeline`.

```python
from vlt.indexing import get_index_detector

detector = get_index_detector(language="bsl")   # or "dgs" for German Sign Language
index_preds = detector.predict_segments(
    nlf_h5, str(OUTPUT / f"{stem}_wilor.h5"), segments, batch_size=64
)

doc.add_tier("Index")
for (start_frame, end_frame), p in zip(segments, index_preds):
    doc.add_segment("Index", start_frame / fps, (end_frame + 1) / fps, p.label)
doc.save(output_eaf)

print(f"Index signs: {sum(p.is_index for p in index_preds)} / {len(index_preds)}")
```

`predict_segments` raises a `ValueError` if a segment has no body detection.
The `vlt index` CLI skips those segments instead. See the
[Index Detection tutorial](indexing.md) for details.

## Batch Processing

Process an entire directory of videos:

```python
from pathlib import Path
import torch

video_dir = Path("data/videos/")
output_dir = Path("data/output/")
output_dir.mkdir(parents=True, exist_ok=True)

from vlt.extraction.wilor import WiLoRExtractor
from vlt.extraction.teaser import TeaserExtractor
from vlt.segmentation import get_segmenter
from vlt.segmentation.postprocess import extract_segments
from vlt.nms import get_nms_detector, NMSConfig
from vlt.io.elan_roundtrip import ElanDocument

seg = get_segmenter("transformer")
det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))

for video_path in sorted(video_dir.glob("*.mp4")):
    stem = video_path.stem
    print(f"\n{'='*60}\nProcessing: {stem}")

    # Extract WiLoR
    wilor_h5 = str(output_dir / f"{stem}_wilor.h5")
    with WiLoRExtractor() as ext:
        ext.load_model()
        result = ext.extract_from_video(str(video_path), wilor_h5)
    fps = result.fps

    # Extract TEASER
    teaser_h5 = str(output_dir / f"{stem}_teaser.h5")
    with TeaserExtractor() as ext:
        ext.load_model()
        ext.extract_from_video(str(video_path), teaser_h5)

    torch.cuda.empty_cache()

    # Segment
    features = seg.load_features(wilor_h5)
    labels = seg.predict(features)
    segments = extract_segments(labels)

    # NMS
    blinks, nms_events, quality = det.detect(teaser_h5)

    # Build ELAN
    doc = ElanDocument.new(video_path=str(video_path))
    doc.add_tier("Segmentation")
    for s, e in segments:
        doc.add_segment("Segmentation", s / fps, e / fps, "SIGN")

    for tier in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
        doc.add_tier(tier)

    for b in blinks:
        doc.add_segment("BLINK", b.start_frame / fps, (b.end_frame + 1) / fps, "blink")
    for ev in nms_events:
        doc.add_segment(ev.tier, ev.start_frame / fps, (ev.end_frame + 1) / fps, ev.label)

    doc.save(str(output_dir / f"{stem}.eaf"))
    print(f"  {len(segments)} segments, {len(blinks)} blinks, {len(nms_events)} NMS events")
```

## Building a Dictionary

Before you can spot glosses (Step 3), you need a dictionary of sign features. Extract one feature per isolated sign video:

```python
from vlt.embedding import get_spotter
from pathlib import Path

spotter = get_spotter("signrep")
dict_dir = Path("data/dictionary/")
dict_dir.mkdir(parents=True, exist_ok=True)

# Process isolated sign videos
for video_path in Path("data/isolated_signs/").glob("*.mp4"):
    gloss = video_path.stem.upper()  # e.g., HELLO.mp4 → HELLO
    result = spotter.extract_dictionary(str(video_path), method="middle")
    result.save_npz(str(dict_dir / f"{gloss}.npz"))
    print(f"  {gloss}: {result.feature.shape}")
```

Then pass the dictionary directory to `spotter.load_dictionary()` in Step 3.

## Next Steps

- [Extraction Tutorial](extraction.md) — detailed configuration for each extractor
- [Segmentation Tutorial](segmentation.md) — tuning the segmenter, evaluation
- [NMS Tutorial](nms.md) — threshold tuning, detector configuration
- [Index Detection Tutorial](indexing.md) — index vs lexical sign classification
- [ELAN Tutorial](elan.md) — reading, modifying, and merging ELAN files
- [Similarity Tutorial](similarity.md) — cross-dataset search and clustering
