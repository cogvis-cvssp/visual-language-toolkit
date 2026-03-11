<p align="center">
  <img src="https://img.shields.io/pypi/v/signlangtk?color=blue&label=PyPI" alt="PyPI">
  <img src="https://img.shields.io/pypi/pyversions/signlangtk" alt="Python">
  <img src="https://img.shields.io/github/license/ed-fish/Sign-Language-Toolkit" alt="License">
  <img src="https://img.shields.io/badge/tests-1673%20passed-brightgreen" alt="Tests">
  <a href="https://sign-language-toolkit.readthedocs.io/"><img src="https://readthedocs.org/projects/sign-language-toolkit/badge/?version=latest" alt="Docs"></a>
</p>

# Sign Language Toolkit (SLTK)

**One command. Raw video in, multi-tier ELAN annotation out.**

SLTK is a research toolkit that extracts 3D hand, body, and face poses from sign language video, segments individual signs, spots glosses from a dictionary, and detects non-manual signals — all assembled into a single ELAN file ready for linguistic analysis.

```bash
pip install "signlangtk[all]"
sltk pipeline video.mp4 -o output/
# → output/video.eaf  (10+ tiers: segmentation, blinks, head nods, mouth, ...)
```

---

## Pipeline Overview

```
┌──────────┐
│ Video    │
│ (.mp4)   │
└────┬─────┘
     │
     ├──► WiLoR ────────► 3D hand keypoints + MANO rotations     → _wilor.h5
     ├──► NLF ──────────► 55 SMPL-X body joints + params         → _nlf.h5
     ├──► TEASER ───────► FLAME face params (jaw, eyes, shape)   → _teaser.h5
     │
     ├──► Segmenter ────► Sign boundaries (BIO labels)
     ├──► SignRep ──────► Gloss spotting (dictionary matching)
     ├──► NMS ──────────► Blinks, nods, shakes, mouth, gaze
     │
     └──► ElanDocument ─► Multi-tier ELAN file (.eaf)
```

---

## Installation

```bash
# Core (ELAN I/O, CLI, corpus tools) — no GPU needed
pip install signlangtk

# With specific extractors (requires CUDA)
pip install "signlangtk[wilor]"          # 3D hands
pip install "signlangtk[nlf]"            # full body
pip install "signlangtk[teaser]"         # face tracking

# Everything
pip install "signlangtk[all]"
```

> **Package name:** `signlangtk` on PyPI, `sltk` for Python imports.

<details>
<summary><b>Development install</b></summary>

```bash
git clone https://github.com/ed-fish/Sign-Language-Toolkit.git
cd Sign-Language-Toolkit
pip install -e ".[dev,api,wilor,nlf,teaser]"
pytest  # 1673 tests
```
</details>

---

## Quick Start

### One-Command Pipeline (CLI)

The fastest way to go from video to ELAN:

```bash
# Full pipeline: extract all poses → segment → detect NMS → build ELAN
sltk pipeline video.mp4 -o output/

# Skip body extraction for speed (hands + face only)
sltk pipeline video.mp4 -o output/ --skip-nlf

# Individual steps
sltk extract wilor video.mp4 -o hands.h5
sltk extract teaser video.mp4 -o face.h5
sltk segment hands.h5 -o segments.eaf -f elan --video video.mp4
sltk nms face.h5 -o nms_output/
```

### Python API

```python
from sltk.extraction.wilor import WiLoRExtractor
from sltk.extraction.teaser import TeaserExtractor
from sltk.segmentation.runner import get_runner
from sltk.segmentation.h5_loader import h5_to_features
from sltk.segmentation.postprocess import extract_segments
from sltk.nms.runner import detect_nms
from sltk.io.elan_roundtrip import ElanDocument

VIDEO, FPS = "recording.mp4", 25.0

# ── Step 1: Extract 3D hand poses ─────────────────────────────────
with WiLoRExtractor() as ext:
    ext.load_model()
    result = ext.extract_from_video(VIDEO, "recording_wilor.h5")
    print(f"{result.num_detections} hand detections across {result.num_frames} frames")

# ── Step 2: Extract face parameters ───────────────────────────────
with TeaserExtractor() as ext:
    ext.load_model()
    ext.extract_from_video(VIDEO, "recording_teaser.h5")

# ── Step 3: Segment signs ─────────────────────────────────────────
features = h5_to_features("recording_wilor.h5")  # (T, 192) MANO features
labels = get_runner().predict(features)            # 0=OUT, 1=IN, 2=BEGIN
segments = extract_segments(labels)                # [(start, end), ...]

# ── Step 4: Detect non-manual signals ─────────────────────────────
blinks, nms_events, quality = detect_nms(
    "recording_teaser.h5", detectors={"all"}
)

# ── Step 5: Assemble multi-tier ELAN file ─────────────────────────
doc = ElanDocument.new(video_path=VIDEO)

doc.add_tier("Segmentation")
for s, e in segments:
    doc.add_segment("Segmentation", s / FPS, e / FPS, "SIGN")

for tier in ["BLINK", "HEAD-NOD", "HEAD-SHAKE", "HEAD-TILT", "MOUTH-MOVEMENT"]:
    doc.add_tier(tier)
for b in blinks:
    doc.add_segment("BLINK", b.start_frame / FPS, b.end_frame / FPS, "blink")
for ev in nms_events:
    doc.add_segment(ev.tier, ev.start_frame / FPS, ev.end_frame / FPS, ev.label)

doc.save("recording.eaf")
```

---

## Extraction

Three GPU extractors share the same interface: `load_model()` → `extract_from_video()`. Weights auto-download from HuggingFace Hub on first use (~3.4 GB total).

### WiLoR — 3D Hand Reconstruction

21 keypoints per hand with MANO rotation matrices. Primary input for sign segmentation.

```python
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig

config = WiLoRConfig(
    device="cuda:0",
    img_batch_size=128,       # reduce for <8GB VRAM
    detection_confidence=0.3,
    use_amp=True,
)
with WiLoRExtractor(config) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_wilor.h5")
```

**Output H5:**
```
video_wilor.h5
├── attrs: fps, num_frames, resolution
├── img_idx        (M,)              # frame index per detection
├── kpts_3d        (M, 21, 3)       # 3D hand keypoints
├── kpts_2d        (M, 21, 2)       # 2D projections
├── right          (M,)             # True = right hand
├── confidence     (M,)             # detection score
├── bboxes         (M, 4)           # hand bounding boxes
└── mano/
    ├── hand_pose      (M, 15, 3, 3)   # joint rotations
    ├── global_orient  (M, 1, 3, 3)    # wrist rotation
    └── betas          (M, 10)          # shape parameters
```

> **Citation required.** WiLoR: Potamias et al., *End-to-end 3D Hand Localization and Reconstruction in-the-wild*, ECCV 2024.

### NLF — Full-Body SMPL-X

55 SMPL-X joints (body + hands + face) with full pose parameters.

```python
from sltk.extraction.nlf import NLFExtractor, NLFConfig

with NLFExtractor(NLFConfig(device="cuda:0")) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_nlf.h5")
```

### TEASER — FLAME Face Parameters

FLAME 3D face parameters: jaw pose, expression, eyelid, shape, and head pose. Uses MediaPipe for face detection. This is the input for NMS detection.

```python
from sltk.extraction.teaser import TeaserExtractor, TeaserConfig

with TeaserExtractor(TeaserConfig(device="cuda:0")) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_teaser.h5")
```

> **Citation required.** TEASER: Liu et al., *Token Enhanced Spatial Modeling for Expressions Reconstruction*, 2025.

### Batch Processing

```python
from pathlib import Path
from sltk.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()
    for video in sorted(Path("videos/").glob("*.mp4")):
        out = f"poses/{video.stem}_wilor.h5"
        result = ext.extract_from_video(str(video), out)
        print(f"  {video.name}: {result.num_detections} hands in {result.num_frames} frames")
```

---

## Sign Segmentation

A 4-layer Transformer that reads WiLoR hand features and predicts per-frame BIO labels.

```bash
# CLI
sltk segment video_wilor.h5 -o segments.eaf -f elan --video video.mp4

# Or directly from video (auto-extracts WiLoR first)
sltk segment video.mp4 -o segments.eaf -f elan
```

```python
# Python
from sltk.segmentation.runner import segment_h5
from sltk.segmentation.output import OutputFormat

segment_h5("video_wilor.h5", output_path="segments.eaf",
           output_format=OutputFormat.ELAN, fps=25.0, media_path="video.mp4")
```

> **Citation required.** He et al., *Improving Continuous Sign Language Recognition with Adapted Image Models*, WACV 2025.

---

## Gloss Spotting

Match detected segments to a dictionary of known signs using SignRep embeddings (768-dim ViT features).

```python
from sltk.embedding.pipeline import SignRepPipeline

pipeline = SignRepPipeline()
continuous = pipeline.extract_continuous("video.mp4", stride=4)
dictionary = pipeline.load_dictionary(["/data/dictionaries/bsldict/signrep/"])

result = pipeline.spot(
    features=continuous,
    segments=[{"segment_id": 0, "start_frame": 12, "end_frame": 45}],
    dictionary=dictionary,
    top_k=5,
)

for seg in result.segments:
    for gl in seg.top_glosses[:3]:
        print(f"  {gl['gloss']} ({gl['similarity']:.3f})")
```

> **Citation required.** SignRep: Wong et al., *Enhancing Self-supervised Sign Representations*, WACV 2025.

---

## Non-Manual Signal Detection

Detect blinks, head nods/shakes/tilts, mouth movements, eyebrow raises, gaze direction, and eye squints from TEASER face data.

```bash
# CLI
sltk nms video_teaser.h5 -o nms_output/
```

```python
from sltk.nms.runner import detect_nms

blinks, nms_events, quality = detect_nms(
    "video_teaser.h5",
    detectors={"all"},
    smpl_path="video_nlf.h5",  # optional: enables gaze detection
)
print(f"{len(blinks)} blinks, {len(nms_events)} NMS events")
print(f"Tracking quality: {quality.detection_rate:.0%}")
```

| Detector | ELAN Tier | Signal | Source |
|----------|-----------|--------|--------|
| `blink` | `BLINK` | Eye closures | TEASER eyelid |
| `nod` | `HEAD-NOD` | Vertical head oscillation | TEASER head pitch |
| `shake` | `HEAD-SHAKE` | Horizontal head oscillation | TEASER head yaw |
| `tilt` | `HEAD-TILT` | Side-to-side tilt | TEASER head roll |
| `mouth` | `MOUTH-MOVEMENT` | Lip/mouth movement | FLAME expression |
| `eyebrow` | `EYEBROW-RAISE` | Eyebrow raise/furrow | FLAME expression |
| `gaze` | `EYE-GAZE` | Gaze direction | NLF eye pose |
| `squint` | `EYE-SQUINT` | Partial eye closure | TEASER eyelid |

---

## ELAN I/O

Read, write, and modify ELAN files while preserving all XML structure.

```python
from sltk.io.elan_roundtrip import ElanDocument

# Create new
doc = ElanDocument.new(video_path="video.mp4")
doc.add_tier("Gloss")
doc.add_segment("Gloss", 0.0, 1.5, "HELLO")
doc.save("output.eaf")

# Open, modify, save (preserves all existing data)
doc = ElanDocument.open("existing.eaf")
doc.add_tier("AutoAnnotation")
doc.add_segment("AutoAnnotation", 1.0, 2.5, "SIGN")
doc.save()
```

---

## CLI Reference

```bash
# Full pipeline
sltk pipeline video.mp4 -o output/
sltk pipeline video.mp4 -o output/ --skip-nlf --skip-nms

# Individual extraction
sltk extract wilor video.mp4 -o hands.h5
sltk extract nlf video.mp4 -o body.h5
sltk extract teaser video.mp4 -o face.h5

# Segmentation
sltk segment hands.h5 -o segments.eaf -f elan --video video.mp4
sltk segment video.mp4                          # auto-extracts WiLoR

# Non-manual signal detection
sltk nms face.h5 -o nms_output/

# Gloss spotting
sltk spot video.mp4 --segments segments.json --dictionary dict/

# Format conversion and utilities
sltk info video_wilor.h5
sltk convert input.npy output.h5 --from mediapipe --to wilor
sltk to-elan segments.json --video video.mp4 -o annotations.eaf
sltk from-elan annotations.eaf -o segments.json --tier Gloss

# Web interface
sltk serve --host 0.0.0.0 --port 8000
```

---

## Web Interface

SLTK includes a React + FastAPI web application for workspace management, processing, and corpus exploration.

```bash
bash scripts/run_dev.sh   # FastAPI :8000 + Vite :5173
```

| Route | Page | Purpose |
|-------|------|---------|
| `/` | Workspaces | Create/switch workspaces, scan directories |
| `/process` | Process | Submit extraction and segmentation jobs |
| `/explore` | Explore | Search glosses, view video clips, corpus stats |
| `/viewer` | Viewer | Video playback with annotation overlay |
| `/analysis/*` | Analysis | Vocabulary, concordance, n-grams, collocations |

---

## Supported Formats

| Format | Extractor | Output |
|--------|-----------|--------|
| WiLoR | `WiLoRExtractor` | 21 keypoints/hand + MANO 3D rotations |
| NLF/SMPL-X | `NLFExtractor` | 55 body joints + full SMPL-X params |
| TEASER/FLAME | `TeaserExtractor` | FLAME face params (jaw, expression, eyelid, shape) |
| MediaPipe | `MediaPipeExtractor` | 33 body + 42 hand + 468 face landmarks |
| RTMPose | `RTMPoseExtractor` | 133 COCO-WholeBody, multi-person |

## Supported Datasets

| Dataset | Language | Type | Size |
|---------|----------|------|------|
| [WLASL](https://dxli94.github.io/WLASL/) | ASL | Isolated | 2,000 classes |
| [ASL-Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | ASL | Isolated | Community-sourced |
| [How2Sign](https://how2sign.github.io/) | ASL | Continuous | 35K sentences |
| [BSLCP](https://bslcorpusproject.org/) | BSL | Continuous | Multi-view corpus |
| [BOBSL](https://www.robots.ox.ac.uk/~vgg/data/bobsl/) | BSL | Continuous | BBC archive |
| [Phoenix-2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) | DGS | Continuous | Weather broadcasts |
| [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/) | CSL | Continuous | Daily conversations |

---

## Model Weights

All weights are auto-downloaded from [HuggingFace Hub](https://huggingface.co/fiskenai/vltk) and cached at `~/.cache/sltk/weights/`. Override paths with environment variables:

| Variable | Model | Size |
|----------|-------|------|
| `SLTK_WILOR_CHECKPOINT` | WiLoR hand model | ~2.5 GB |
| `SLTK_NLF_MODEL` | NLF body model | ~540 MB |
| `SLTK_TEASER_CHECKPOINT` | TEASER face model | ~350 MB |
| `SLTK_SIGNREP_CHECKPOINT` | SignRep embedding model | ~350 MB |
| `SLTK_SEGMENTOR_V2_CHECKPOINT` | Segmenter model | ~180 MB |

---

## Testing

```bash
pytest                       # Full suite (1673 tests)
pytest -m "not slow"         # Skip slow GPU tests
pytest tests/test_nms.py     # Single module
```

## Documentation

Full documentation at **[sign-language-toolkit.readthedocs.io](https://sign-language-toolkit.readthedocs.io/)**

## License

**CC-BY-NC-ND-4.0** (Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International)

### Third-Party Licenses

SLTK bundles or depends on models with their own license terms:

| Component | License | Link |
|-----------|---------|------|
| **MANO** (hand model) | Non-commercial | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/license.html) |
| **SMPL-X** (body model) | Non-commercial | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/license.html) |
| **FLAME** (face model) | Non-commercial | [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de/license.html) |
| **WiLoR** | Apache 2.0 | [Potamias et al., 2024](https://github.com/warmshao/WiLoR) |
| **TEASER** | See paper | [Liu et al., 2025](https://github.com/Pixel-Talk/TEASER) |
| **NLF** | See repository | [Sarandi et al.](https://github.com/isarandi/nlf) |

## Citation

If you use SLTK in your research, please cite the relevant extraction models (WiLoR, TEASER, NLF), the segmentation model (He et al., 2025), and/or SignRep (Wong et al., 2025) as noted in each section above.
