# Visual Language Toolkit (VLT)

**One command. Raw video in, multi-tier ELAN annotation out.**

VLT is a Python research toolkit that takes sign language video and produces rich, multi-tier ELAN annotation files — extracting 3D hand, body, and face poses, segmenting individual signs, spotting glosses from a dictionary, classifying index (pointing) signs, and detecting non-manual signals like blinks, head nods, and mouth movements.

---

## The Pipeline

```
┌──────────┐
│  Video   │
│  (.mp4)  │
└────┬─────┘
     │
     ├──► WiLoR ────────► 3D hand keypoints + MANO rotations       → _wilor.h5
     ├──► NLF ──────────► 55 SMPL-X body joints + parameters       → _nlf.h5
     ├──► TEASER ───────► FLAME face params (jaw, eyes, shape)     → _teaser.h5
     │
     ├──► Segmenter ────► Sign boundaries (BIO labels)
     ├──► SignRep ──────► Gloss spotting (dictionary matching)
     ├──► IPN ──────────► Index (pointing) vs lexical per segment
     ├──► NMS ──────────► Blinks, nods, shakes, mouth, gaze
     │
     └──► ElanDocument ─► Multi-tier ELAN file (.eaf)
```

The entire pipeline runs with a single CLI command:

```bash
vlt pipeline video.mp4 -o output/
# → output/video.eaf  (10+ tiers: segmentation, blinks, head nods, mouth, gaze, ...)
```

---

## Install

```bash
# Core library (ELAN I/O, datasets, analysis, CLI) — no GPU needed
pip install visual-language-toolkit==1.0.0b1

# With GPU extraction backends
pip install "visual-language-toolkit[wilor,nlf,teaser]==1.0.0b1"

# Everything
pip install "visual-language-toolkit[all]==1.0.0b1"
```

> **Package name:** `visual-language-toolkit` on PyPI, `vlt` for Python imports.

See the [Installation Guide](getting-started/installation.md) for GPU setup, weight management, and troubleshooting.

---

## Quick Start

### From the Command Line

```bash
# Full pipeline: extract → segment → detect NMS → build ELAN
vlt pipeline video.mp4 -o output/

# Individual steps
vlt extract wilor video.mp4 -o hands.h5
vlt extract teaser video.mp4 -o face.h5
vlt segment hands.h5 -o segments.eaf -f elan --video video.mp4
vlt nms face.h5 -o nms_output/

# Index (pointing) vs lexical, per segment (needs NLF body + WiLoR hands)
vlt index body.h5 hands.h5 -s segments.json -l bsl --eaf-out segments.eaf
```

### From Python

```python
from vlt.extraction.wilor import WiLoRExtractor
from vlt.extraction.teaser import TeaserExtractor
from vlt.segmentation import get_segmenter
from vlt.segmentation.postprocess import extract_segments
from vlt.nms import get_nms_detector, NMSConfig
from vlt.io.elan_roundtrip import ElanDocument

VIDEO, FPS = "recording.mp4", 25.0

# Extract 3D hand poses
with WiLoRExtractor() as ext:
    ext.load_model()
    result = ext.extract_from_video(VIDEO, "recording_wilor.h5")
    print(f"{result.num_detections} hand detections across {result.num_frames} frames")

# Extract face parameters
with TeaserExtractor() as ext:
    ext.load_model()
    ext.extract_from_video(VIDEO, "recording_teaser.h5")

# Segment signs from hand features
seg = get_segmenter("transformer")                  # cached; loads the model once
features = seg.load_features("recording_wilor.h5")  # (T, 192) MANO features
labels = seg.predict(features)                      # 0=OUT, 1=IN, 2=BEGIN
segments = extract_segments(labels)                 # [(start, end), ...]

# Detect non-manual signals from face data
det = get_nms_detector("teaser", config=NMSConfig(detectors={"all"}))
blinks, nms_events, quality = det.detect("recording_teaser.h5")

# Assemble multi-tier ELAN file
doc = ElanDocument.new(video_path=VIDEO)
doc.add_tier("Segmentation")
for s, e in segments:
    doc.add_segment("Segmentation", s / FPS, e / FPS, "SIGN")

# One tier per detected NMS type.
# Possible tiers: BLINK, HEAD-NOD, HEAD-SHAKE, HEAD-TILT, MOUTH-MOVEMENT,
# EYEBROW-RAISE, EYEBROW-FURROW, EYE-GAZE, EYE-SQUINT (see "Available Detectors" in the NMS tutorial)
for tier in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
    doc.add_tier(tier)
for b in blinks:
    doc.add_segment("BLINK", b.start_frame / FPS, b.end_frame / FPS, "blink")
for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / FPS, ev.end_frame / FPS, ev.label)

doc.save("recording.eaf")
```

---

## What VLT Produces

Running the full pipeline on a video generates an ELAN file with these tiers:

| Tier | Source | Content |
|------|--------|---------|
| `Segmentation` | WiLoR + Transformer | Sign boundary regions |
| `Gloss-Rank1` | SignRep + dictionary | Best-matching gloss per segment |
| `BLINK` | TEASER eyelid | Eye closures |
| `HEAD-NOD` | TEASER head pitch | Vertical head oscillation |
| `HEAD-SHAKE` | TEASER head yaw | Horizontal head oscillation |
| `HEAD-TILT` | TEASER head roll | Side-to-side tilt |
| `MOUTH-MOVEMENT` | FLAME expression | Lip and mouth movement |
| `EYEBROW-RAISE` | FLAME expression | Eyebrow raise |
| `EYEBROW-FURROW` | FLAME expression | Eyebrow furrow |
| `EYE-GAZE` | NLF eye pose | Gaze direction |
| `EYE-SQUINT` | TEASER eyelid | Partial eye closure |

Index detection is a separate step: `vlt index ... --eaf-out video.eaf` adds an
`Index` tier (`index` / `lexical` per segment). See [Index Detection](tutorials/indexing.md).

---

## Extraction Backends

Four pose estimation backends share the same interface (a fifth, RTMPose, ships
in-tree but is not currently registered):

| Extractor | Output | GPU | Use Case |
|-----------|--------|-----|----------|
| **WiLoR** | 21 keypoints/hand + MANO rotations | Yes | Sign segmentation, hand analysis |
| **NLF** | 55 SMPL-X body joints + parameters | Yes | Full-body pose, eye gaze (NMS) |
| **TEASER** | FLAME face params (jaw, expression, eyelid) | Yes | Non-manual signal detection |
| **MediaPipe** | 33 body + 42 hand + 468 face landmarks | No | Quick prototyping, CPU-only |

```python
# All extractors follow the same pattern
with SomeExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "output.h5")
```

Weights auto-download from HuggingFace Hub on first use (~3.4 GB total).

---

## Supported Datasets

Built-in loaders for major sign language datasets:

| Dataset | Language | Type | Size |
|---------|----------|------|------|
| [WLASL](https://dxli94.github.io/WLASL/) | ASL | Isolated | 2,000 classes |
| [ASL-Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | ASL | Isolated | Community-sourced |
| [How2Sign](https://how2sign.github.io/) | ASL | Continuous | 35K sentences |
| [BSLCP](https://bslcorpusproject.org/) | BSL | Continuous | Multi-view corpus |
| [BOBSL](https://www.robots.ox.ac.uk/~vgg/data/bobsl/) | BSL | Continuous | BBC archive |
| [Phoenix-2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) | DGS | Continuous | Weather broadcasts |
| [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/) | CSL | Continuous | Daily conversations |

```python
from vlt.data.datasets import WLASLDataset

dataset = WLASLDataset(root="/path/to/wlasl", split="train", num_classes=100)
sample = dataset[0]
print(f"{sample.glosses[0]}: {sample.video_path}")
```

---

## Tutorials

Step-by-step guides for every part of the toolkit:

- **[End-to-End Pipeline](tutorials/full_pipeline.md)** — Video to multi-tier ELAN file in 5 steps
- **[Pose Extraction](tutorials/extraction.md)** — WiLoR hands, NLF body, TEASER face, MediaPipe
- **[Sign Segmentation](tutorials/segmentation.md)** — Automatic sign boundary detection with BIO labels
- **[Index Detection](tutorials/indexing.md)** — Classify segments as index (pointing) or lexical signs
- **[Gloss Spotting](tutorials/similarity.md)** — Dictionary matching with SignRep embeddings
- **[Dictionary Matching](tutorials/signmatch.md)** — Find dictionary signs in continuous video with SignMatch
- **[Non-Manual Signals](tutorials/nms.md)** — Blinks, nods, shakes, mouth, gaze detection
- **[Feature Processing](tutorials/processing.md)** — Pose features and normalization
- **[ELAN Files](tutorials/elan.md)** — Reading, writing, and merging annotation files
- **[Working with Datasets](tutorials/datasets.md)** — Loading and exploring sign language corpora
- **[Evaluation Metrics](tutorials/metrics.md)** — Translation, production, and segmentation evaluation

## Getting Started

- [Installation](getting-started/installation.md) — Install options, GPU setup, weight management
- [Quick Start](getting-started/quickstart.md) — Load a dataset, extract poses, run the pipeline
- [Configuration](getting-started/configuration.md) — Environment variables and extractor configs

## Concepts

- [Core Data Types](concepts/data-types.md) — `PoseSequence`, `Segment`/`SegmentList`, `Sample`, `DetectionSequence`, `ExtractionResult`
- [Runners & the Model Lifecycle](concepts/runners.md) — load-once / run-many: extractors, the segmentation runner, NMS, and embedding

## API Reference

- [Overview](api/overview.md) — Architecture and module map
- [Extraction](api/extraction.md) — All extractor classes and configs
- [Segmentation](api/segmentation.md) — Segmenter runner and post-processing
- [Indexing](api/indexing.md) — Index Proposal Network (IPN) detector and H5 adapter
- [Embedding](api/embedding.md) — SignRep and SignMatch pipelines and similarity search
- [Processing](api/processing.md) — Feature computation and normalization
- [I/O](api/io.md) — ELAN and H5 file handling
- [Metrics](api/metrics.md) — Evaluation metrics
- [CLI](api/cli.md) — Command-line interface reference
- [Datasets](datasets/overview.md) — Dataset loader reference

---

## License

**PolyForm Noncommercial License 1.0.0** — free for non-commercial use. See [LICENSE](https://github.com/cogvis-cvssp/visual-language-toolkit/blob/main/LICENSE) for details.

VLT bundles models with their own license terms (MANO, SMPL-X, FLAME are non-commercial). See [Contributing](contributing.md) for third-party license details.
