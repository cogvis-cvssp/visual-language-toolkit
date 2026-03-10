# SLTK

**Sign Language Toolkit** — A Python library for sign language video processing. Complete pipeline from raw video to rich, multi-tier ELAN annotation files.

## What SLTK Does

```
Video (.mp4)
    │
    ├─ WiLoR ──────► 3D hand keypoints + MANO rotations
    ├─ NLF ────────► Full-body SMPL-X pose
    ├─ TEASER ─────► FLAME face parameters
    │
    ├─ Segmenter ──► Sign boundaries
    ├─ SignRep ────► Gloss spotting (dictionary matching)
    ├─ NMS ────────► Blinks, nods, shakes, mouth, gaze
    │
    └─ All results ► Multi-tier ELAN file (.eaf)
```

## Installation

```bash
pip install signlangtk                    # Core library
pip install "signlangtk[wilor,nlf,teaser]"  # With GPU extraction
pip install "signlangtk[all]"             # Everything
```

See the [Installation Guide](getting-started/installation.md) for GPU setup and detailed instructions.

## Quick Example

```python
from sltk.extraction.wilor import WiLoRExtractor
from sltk.extraction.teaser import TeaserExtractor
from sltk.segmentation.runner import get_runner
from sltk.segmentation.h5_loader import h5_to_features
from sltk.segmentation.postprocess import extract_segments
from sltk.nms.runner import detect_nms, export_results
from sltk.io.elan_roundtrip import ElanDocument

# Extract hand poses
with WiLoRExtractor() as ext:
    ext.load_model()
    ext.extract_from_video("video.mp4", "video_wilor.h5")

# Extract face parameters
with TeaserExtractor() as ext:
    ext.load_model()
    ext.extract_from_video("video.mp4", "video_teaser.h5")

# Segment signs
features = h5_to_features("video_wilor.h5")
labels = get_runner().predict(features)
segments = extract_segments(labels)

# Detect non-manual signals
blinks, nms_events, quality = detect_nms("video_teaser.h5", detectors={"all"})

# Build multi-tier ELAN file
doc = ElanDocument.new(video_path="video.mp4")
doc.add_tier("Segmentation")
for s, e in segments:
    doc.add_segment("Segmentation", s / 25.0, e / 25.0, "SIGN")
for tier in ["BLINK", "HEAD-NOD", "HEAD-SHAKE"]:
    doc.add_tier(tier)
for b in blinks:
    doc.add_segment("BLINK", b.start_frame / 25.0, b.end_frame / 25.0, "blink")
for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / 25.0, ev.end_frame / 25.0, ev.label)
doc.save("video_annotated.eaf")
```

## Tutorials

- **[End-to-End Pipeline](tutorials/full_pipeline.md)** — Video to multi-tier ELAN file
- **[Pose Extraction](tutorials/extraction.md)** — WiLoR hands, NLF body, TEASER face
- **[Sign Segmentation](tutorials/segmentation.md)** — Automatic sign boundary detection
- **[Gloss Spotting](tutorials/similarity.md)** — Dictionary matching with SignRep
- **[Non-Manual Signals](tutorials/nms.md)** — Blinks, nods, mouth, gaze detection
- **[Feature Processing](tutorials/processing.md)** — Pose features and normalization
- **[ELAN Files](tutorials/elan.md)** — Reading, writing, and merging annotations

## Getting Started

- [Installation](getting-started/installation.md)
- [Quick Start](getting-started/quickstart.md)
- [Configuration](getting-started/configuration.md)
- [Frontend Setup](getting-started/frontend.md)

## API Reference

- [Overview](api/overview.md)
- [Extraction](api/extraction.md)
- [Segmentation](api/segmentation.md)
- [Embedding](api/embedding.md)
- [I/O](api/io.md)
- [Processing](api/processing.md)
- [Analysis](api/analysis.md)
- [Datasets](datasets/overview.md)
- [REST API](api/rest-api.md)

## Supported Pose Formats

| Format | Extractor | Output |
|--------|-----------|--------|
| WiLoR | `WiLoRExtractor` | 21 keypoints/hand + MANO rotations |
| NLF/SMPL-X | `NLFExtractor` | 55 body joints + parameters |
| TEASER/FLAME | `TeaserExtractor` | Face parameters (jaw, expression, eyelid) |
| MediaPipe | `MediaPipeExtractor` | 33 body + 42 hands + 468 face |
| RTMPose | `RTMPoseExtractor` | 133 COCO-WholeBody, multi-person |

## Supported Datasets

| Dataset | Language | Type | Size |
|---------|----------|------|------|
| WLASL | ASL | Isolated | 2000 classes |
| ASL-Citizen | ASL | Isolated | Community-sourced |
| How2Sign | ASL | Continuous | 35K sentences |
| BSLCP | BSL | Continuous | Multi-view corpus |
| BOBSL | BSL | Continuous | BBC archive |
| Phoenix-2014T | DGS | Continuous | Weather broadcasts |
| CSL-Daily | CSL | Continuous | Daily conversations |

## License

CC-BY-NC-4.0
