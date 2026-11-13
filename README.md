<p align="center">
  <img src="https://img.shields.io/pypi/v/visual-language-toolkit?color=blue&label=PyPI" alt="PyPI">
  <img src="https://img.shields.io/pypi/pyversions/visual-language-toolkit" alt="Python">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange" alt="License"></a>
  <img src="https://img.shields.io/badge/tests-947%20passed-brightgreen" alt="Tests">
  <a href="https://visual-language-toolkit.readthedocs.io/"><img src="https://readthedocs.org/projects/visual-language-toolkit/badge/?version=latest" alt="Docs"></a>
  <a href="https://discord.gg/naTCFCaf8V"><img src="https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

# Visual Language Toolkit (VLT)

| [Tutorials](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/full_pipeline/) | [Documentation](https://visual-language-toolkit.readthedocs.io/) | [Notebooks](notebooks/) | [Contributing](https://visual-language-toolkit.readthedocs.io/en/latest/contributing/) | [PyPI](https://pypi.org/project/visual-language-toolkit/) | [Discord](https://discord.gg/naTCFCaf8V) |

#

## What VLT Offers..

- VLT is a **source-available**, free-for-non-commercial-use Python toolkit that accelerates **sign language research** and makes SOTA computer vision tools and resources easily availble to linguists and other people working in Sign Language and AI. 

- It provides a complete pipeline for **pose extraction**, **sign segmentation**, **gloss spotting**, **non-manual signal detection**, and **evaluation** — all with a single CLI or Python API.

- VLT brings together state-of-the-art models (WiLoR, NLF, TEASER, SignRep) behind a unified interface, so researchers can focus on linguistics rather than engineering.

## Vision

- We believe the field needs a **holistic toolkit** that jointly supports the full research workflow: video processing, pose extraction, temporal analysis, and standardized evaluation.

- VLT is designed for **reproducibility**: such that every metric, extraction step, and analysis tool uses the same data structures and can be run from a single CLI command or Python script.

#

## Quick Start

### Installation

```bash
# Core library (ELAN I/O, CLI, dataset loaders) — no GPU needed
pip install --pre visual-language-toolkit

# With GPU extraction backends
pip install --pre "visual-language-toolkit[wilor,nlf,teaser]"

# Everything
pip install --pre "visual-language-toolkit[all]"
```

> **Package name:** `visual-language-toolkit` on PyPI, `vlt` for Python imports and the command line. Releases before 1.0.0 are pre-releases, so pip needs `--pre`.

<details>
<summary><b>Development install</b></summary>

```bash
git clone https://github.com/cogvis-cvssp/visual-language-toolkit.git
cd visual-language-toolkit
pip install -e ".[dev,wilor,nlf,teaser]"
pytest  # ~947 tests
```
</details>

### One-Command Pipeline

Example sample data ships in `sample-data/`: a 7s How2Sign continuous clip
(`sample-data/example.mp4`) and 59 isolated ASL Citizen sign clips for the
gloss-spotting demo (`sample-data/spotting_dictionary/`). See
`sample-data/README.md`.

```bash
vlt pipeline video.mp4 -o output/
# → output/video.eaf  (10+ tiers: segmentation, blinks, head nods, mouth, gaze, ...)
```

### Python API

```python
from vlt.extraction.wilor import WiLoRExtractor
from vlt.extraction.teaser import TeaserExtractor
from vlt.segmentation.runner import get_runner
from vlt.segmentation.h5_loader import h5_to_features
from vlt.segmentation.postprocess import extract_segments
from vlt.nms.runner import detect_nms
from vlt.io.elan_roundtrip import ElanDocument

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

# One tier per detected NMS type.
# Possible tiers: BLINK, HEAD-NOD, HEAD-SHAKE, HEAD-TILT, MOUTH-MOVEMENT,
# EYEBROW-RAISE, EYEBROW-FURROW, EYE-GAZE, EYE-SQUINT (see docs/tutorials/nms.md)
for tier in dict.fromkeys(["BLINK"] + [ev.tier for ev in nms_events]):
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
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig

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


### NLF — Full-Body SMPL-X

55 SMPL-X joints (body + hands + face) with full pose parameters.

```python
from vlt.extraction.nlf import NLFExtractor, NLFConfig

with NLFExtractor(NLFConfig(device="cuda:0")) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_nlf.h5")
```

### TEASER — FLAME Face Parameters

FLAME 3D face parameters: jaw pose, expression, eyelid, shape, and head pose. Uses MediaPipe for face detection. This is the input for NMS detection.

```python
from vlt.extraction.teaser import TeaserExtractor, TeaserConfig

with TeaserExtractor(TeaserConfig(device="cuda:0")) as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "video_teaser.h5")
```


### Batch Processing

```python
from pathlib import Path
from vlt.extraction.wilor import WiLoRExtractor

with WiLoRExtractor() as ext:
    ext.load_model()
    result = ext.extract_from_video("video.mp4", "hands.h5")
    print(f"{result.num_detections} hands across {result.num_frames} frames")
```

---

## Sign Segmentation

A 4-layer Transformer that reads WiLoR hand features and predicts per-frame BIO labels.

```bash
# CLI
vlt segment video_wilor.h5 -o segments.eaf -f elan --video video.mp4

# Or directly from video (auto-extracts WiLoR first)
vlt segment video.mp4 -o segments.eaf -f elan
```

```python
# Python
from vlt.segmentation.runner import segment_h5
from vlt.segmentation.output import OutputFormat

segment_h5("video_wilor.h5", output_path="segments.eaf",
           output_format=OutputFormat.ELAN, fps=25.0, media_path="video.mp4")
```


---

## Index Detection

Classify each detected sign segment as **index** (pointing) or **lexical** using the
Index Proposal Network (IPN): an SL-GCN encoder over SMPL-X body + WiLoR hand keypoints.
Two released models, selected by sign language (`bsl` / `dgs`).

```bash
# CLI (add --eaf-out video.eaf to also write an "Index" ELAN tier)
vlt index video_nlf.h5 video_wilor.h5 -s segments.json -l bsl -o index.json
```

```python
# Python
from vlt.indexing import get_index_detector

detector = get_index_detector(language="bsl")   # cached; loads the model once
pred = detector.predict(body, right, left)       # body (T,55,3), right/left (T,21,3)
pred.label, pred.probability                      # ("index", 0.97)

# Straight from VLT per-video H5 files:
preds = detector.predict_segments("video_nlf.h5", "video_wilor.h5", segments=[(10, 34)])
```

Install with `pip install --pre "visual-language-toolkit[indexing]"` (requires torch >= 2.9). See the
[Indexing API reference](https://visual-language-toolkit.readthedocs.io/en/latest/api/indexing/)
for details.

---

## Gloss Spotting

Match detected segments to a dictionary of known signs using SignRep embeddings (768-dim ViT features).

```python
from vlt.embedding.pipeline import SignRepPipeline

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


---

## Non-Manual Signal Detection

Detect blinks, head nods/shakes/tilts, mouth movements, eyebrow raises, gaze direction, and eye squints from TEASER face data.

```bash
# CLI
vlt nms video_teaser.h5 -o nms_output/
```

```python
from vlt.nms.runner import detect_nms

blinks, nms_events, quality = detect_nms(
    "video_teaser.h5",
    detectors={"all"},
    smpl_path="video_nlf.h5",  # optional: enables gaze detection
)
print(f"{len(blinks)} blinks, {len(nms_events)} NMS events")
print(f"Tracking quality: {quality.detection_rate:.0%}")
```

| Detector | ELAN Tier | Signal | Source Data |
|----------|-----------|--------|-------------|
| **[Blink](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/nms/)** | `BLINK` | Eye closures | TEASER eyelid |
| **Nod** | `HEAD-NOD` | Vertical head oscillation | TEASER head pitch |
| **Shake** | `HEAD-SHAKE` | Horizontal head oscillation | TEASER head yaw |
| **Tilt** | `HEAD-TILT` | Side-to-side tilt | TEASER head roll |
| **Mouth** | `MOUTH-MOVEMENT` | Lip and mouth movement | FLAME expression |
| **Eyebrow** | `EYEBROW-RAISE` | Eyebrow raise | FLAME expression |
| **Eyebrow** | `EYEBROW-FURROW` | Eyebrow furrow | FLAME expression |
| **Gaze** | `EYE-GAZE` | Gaze direction | NLF eye pose |
| **Squint** | `EYE-SQUINT` | Partial eye closure | TEASER eyelid |

### Evaluation Metrics

Standardized metrics for translation, production (pose & video), and segmentation evaluation. See the [Metrics tutorial](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/metrics/) and [notebook](notebooks/04_evaluation_metrics.ipynb).

| Task | Metrics | Dependencies |
|------|---------|--------------|
| **[Translation](https://visual-language-toolkit.readthedocs.io/en/latest/api/metrics/#translation-metrics)** | BLEU-1/2/3/4, ROUGE-L, chrF/chrF++, TER, METEOR, WER | `visual-language-toolkit[metrics]` |
| **[Translation (neural)](https://visual-language-toolkit.readthedocs.io/en/latest/api/metrics/#bertscore)** | BLEURT, BERTScore | `visual-language-toolkit[metrics-neural]` |
| **[Production — Pose](https://visual-language-toolkit.readthedocs.io/en/latest/api/metrics/#pose-metrics)** | MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD | core (numpy/scipy) |
| **[Production — Video](https://visual-language-toolkit.readthedocs.io/en/latest/api/metrics/#video-quality-metrics)** | SSIM, PSNR, FID | `visual-language-toolkit[metrics-video]` |
| **[Segmentation](https://visual-language-toolkit.readthedocs.io/en/latest/api/metrics/#segmentation-metrics)** | Boundary F1, IoU, frame accuracy, label P/R/F1, confusion matrix | core |

### ROI Cropping

GPU-accelerated region-of-interest cropping for lips, hands, and other body regions. See the [Cropping API](https://visual-language-toolkit.readthedocs.io/en/latest/api/cropping/).

```python
from vlt.cropping import crop_lips_from_video

crops, frame_indices, bboxes = crop_lips_from_video("video.mp4", output_size=96)
```

### Visualization

Skeleton and 3D mesh overlay rendering on video frames. See the [Visualization API](https://visual-language-toolkit.readthedocs.io/en/latest/api/visualization/).

```python
from vlt.visualization import generate_overlay_video
generate_overlay_video("video.mp4", "video_wilor.h5", "overlay.mp4", viz_type="wilor")
```

### ELAN I/O

| Feature | Description |
|---------|-------------|
| **Read/Write** | Full ELAN (.eaf) round-trip preserving all XML structure |
| **Create** | Build multi-tier ELAN files programmatically |
| **Merge** | Combine tiers from multiple ELAN files |
| **Export** | Convert to/from JSON, CSV, and other formats |

See the [ELAN tutorial](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/elan/).

#

## Supported Datasets

Built-in loaders for major sign language datasets:

| Dataset | Language | Type | Size | Tutorial |
|---------|----------|------|------|----------|
| [WLASL](https://dxli94.github.io/WLASL/) | ASL | Isolated | 2,000 classes | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [ASL-Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) | ASL | Isolated | Community-sourced | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [How2Sign](https://how2sign.github.io/) | ASL | Continuous | 35K sentences | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [BSLCP](https://bslcorpusproject.org/) | BSL | Continuous | Multi-view corpus | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [BOBSL](https://www.robots.ox.ac.uk/~vgg/data/bobsl/) | BSL | Continuous | BBC archive | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [Phoenix-2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) | DGS | Continuous | Weather broadcasts | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |
| [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/) | CSL | Continuous | Daily conversations | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) |

#

## Additional Features

- **Pipeline CLI:** Single command from raw video to multi-tier ELAN file (`vlt pipeline`)
- **Unified Pose Format:** `PoseSequence` class normalizes all backends to `(T, N, C)` arrays with format conversion
- **ROI Cropping:** GPU-accelerated lip, hand, and generic region cropping for data loading and preprocessing
- **Visualization:** Skeleton overlay and 3D mesh projection rendering
- **Batch Processing:** All extractors support directory-level batch processing
- **Model Weight Management:** Auto-download from HuggingFace Hub with environment variable overrides
- **Modular Install:** Optional dependency groups (`[wilor]`, `[metrics]`, `[nlf]`, etc.) keep the base lightweight

#

## CLI Reference

```bash
# Full pipeline
vlt pipeline video.mp4 -o output/

# Pose extraction
vlt extract wilor video.mp4 -o hands.h5
vlt extract nlf video.mp4 -o body.h5
vlt extract teaser video.mp4 -o face.h5

# Sign segmentation
vlt segment hands.h5 -o segments.eaf -f elan --video video.mp4

# Non-manual signal detection
vlt nms face.h5 -o nms_output/

# Index (pointing) vs lexical classification
vlt index body.h5 hands.h5 -s segments.json -l bsl -o index.json

# Gloss spotting
vlt spot video.mp4 --segments segments.json --dictionary dict/

# Evaluation
vlt evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf
vlt evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck
vlt evaluate preds.eaf refs.eaf --task segmentation

# ELAN utilities
vlt to-elan segments.json --video video.mp4 -o annotations.eaf
vlt from-elan annotations.eaf -o segments.json --tier Gloss
vlt info video_wilor.h5
```

See the full [CLI documentation](https://visual-language-toolkit.readthedocs.io/en/latest/api/cli/).

#

## Tutorials & Notebooks

| # | Tutorial | Notebook | Description |
|---|----------|----------|-------------|
| 00 | — | [Notebook](notebooks/00_foundations.ipynb) | **Foundations:** core data types, H5 schemas, the extractor contract (start here) |
| 01 | [Pose Extraction](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/extraction/) | [Notebook](notebooks/01_pose_extraction.ipynb) | WiLoR hands, NLF body, TEASER face, MediaPipe |
| 02 | [Segmentation & Spotting](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/segmentation/) | [Notebook](notebooks/02_segmentation_and_spotting.ipynb) | Sign boundaries, dictionary matching |
| 03 | [NMS & ELAN](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/nms/) | [Notebook](notebooks/03_nms_and_elan.ipynb) | Non-manual signals, ELAN file assembly |
| 04 | [Evaluation Metrics](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/metrics/) | [Notebook](notebooks/04_evaluation_metrics.ipynb) | Translation, production, segmentation metrics |
| 05 | [ELAN Files](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/elan/) | — | Reading, writing, merging annotation files |
| 06 | [Datasets](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/datasets/) | — | Loading and exploring sign language corpora |
| 07 | [Feature Processing](https://visual-language-toolkit.readthedocs.io/en/latest/tutorials/processing/) | [Notebook](notebooks/08_pose_processing.ipynb) | Pose features and normalization |
| 10 | [Extending VLT](https://visual-language-toolkit.readthedocs.io/en/latest/extending/) | [Notebook](notebooks/10_extending_vlt.ipynb) | Add a segmenter, spotter, extractor, metric, format, detector, … |

#

## Model Weights

All weights auto-download from [HuggingFace Hub](https://huggingface.co/cogvis-cvssp/vltk) and cache at `~/.cache/vlt/weights/`.

| Model | Size | Source | Env Override |
|-------|------|--------|-------------|
| WiLoR (hands) | ~2.5 GB | HF Hub (auto) | `VLT_WILOR_CHECKPOINT` |
| NLF (body) | ~540 MB | HF Hub (auto) | `VLT_NLF_MODEL` |
| TEASER (face) | ~350 MB | HF Hub (auto) | `VLT_TEASER_CHECKPOINT` |
| SignRep (embedding) | ~350 MB | HF Hub (auto) | `VLT_SIGNREP_CHECKPOINT` |
| Segmenter | ~180 MB | HF Hub (auto) | `VLT_SEGMENTOR_V2_CHECKPOINT` |
| IPN (index detection, B + M models) | ~60 MB | HF Hub (auto) | `VLT_IPN_DIR` |
| **MANO** (hand model) | ~6 MB | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) ⚠️ | `VLT_MANO_DIR` |
| **SMPL-X** (body model, NLF) | ~300 MB | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) ⚠️ | `VLT_SMPLX_MODEL` |
| **FLAME** (face model, TEASER) | ~150 MB | [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) ⚠️ | `VLT_FLAME_ASSETS_DIR` |
| **SMPL-X assets dir** (EHM / viz) | ~500 MB | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) ⚠️ | `VLT_SMPLX_ASSETS_DIR` |

⚠️ MANO, SMPL-X, and FLAME require registration on the authors' websites and cannot be auto-downloaded. See the [Installation Guide](https://visual-language-toolkit.readthedocs.io/en/latest/getting-started/installation/#mano-and-smpl-x-models-license-gated) for step-by-step setup instructions.

Set `VLT_AUTO_DOWNLOAD=1` to skip the confirmation prompt for HF models. Set `VLT_WEIGHTS_DIR` to override the cache location.

#

## Testing

```bash
pytest                       # Full suite (~947 tests)
pytest -m "not slow"         # Skip slow GPU/neural tests
pytest tests/test_metrics.py # Single module
```

#

## Documentation

Full documentation at **[visual-language-toolkit.readthedocs.io](https://visual-language-toolkit.readthedocs.io/)**

| Section | Content |
|---------|---------|
| [Installation](https://visual-language-toolkit.readthedocs.io/en/latest/getting-started/installation/) | Install options, GPU setup, weight management |
| [Quick Start](https://visual-language-toolkit.readthedocs.io/en/latest/getting-started/quickstart/) | First steps with VLT |
| [API Reference](https://visual-language-toolkit.readthedocs.io/en/latest/api/overview/) | Full Python API docs |
| [Cropping](https://visual-language-toolkit.readthedocs.io/en/latest/api/cropping/) | ROI and lip cropping |
| [NMS Detection](https://visual-language-toolkit.readthedocs.io/en/latest/api/nms/) | Non-manual signal detection API |
| [Visualization](https://visual-language-toolkit.readthedocs.io/en/latest/api/visualization/) | Skeleton and mesh overlays |
| [CLI Reference](https://visual-language-toolkit.readthedocs.io/en/latest/api/cli/) | Command-line interface |

#

## Stability

Each part of the toolkit is labelled **Stable** or **Experimental**. Experimental code is tested less thoroughly, may change or break between releases, and prints an `ExperimentalWarning` the first time you use it.

| Label | Modules |
|-------|---------|
| **Stable** | `extraction`, `segmentation`, `embedding`, `indexing`, `io`, `data`, `metrics`, `processing`, `cropping`, `visualization`, `weights`, `cli` |
| **Experimental** | `nms` (non-manual signal detection), `tracking` (person tracking) |

Silence the warning with `warnings.filterwarnings("ignore", category=vlt.ExperimentalWarning)`. Some stable modules depend on third-party models with their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

#

## Community

Join the development community on **[Discord](https://discord.gg/naTCFCaf8V)** to ask questions, share what you are building, and discuss the toolkit with the developers and other users. Bug reports and feature requests belong in the GitHub issue tracker so they are not lost.

#

## License

**[PolyForm Noncommercial License 1.0.0](LICENSE)**: free to use, modify and share for non-commercial purposes (personal use, research, teaching, charities, educational and public research institutions). Commercial use is not permitted. This is a source-available licence, not an OSI open-source one.

Contributions are accepted under the same licence and need a DCO sign-off (`git commit -s`); see [CONTRIBUTING.md](CONTRIBUTING.md).

The SignMatch code in `vlt/embedding/signmatch/` keeps its own [non-commercial licence](vlt/embedding/signmatch/LICENSE).

### Third-Party Licenses

VLT bundles or depends on models with their own license terms. The full list, including bundled code and open issues, is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Component | License | Link |
|-----------|---------|------|
| **MANO** (hand model) | Non-commercial | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/license.html) |
| **SMPL-X** (body model) | Non-commercial | [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de/modellicense.html) |
| **FLAME** (face model) | Non-commercial / CC-BY-4.0 (2023+) | [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) |
| **WiLoR** | CC BY-NC-ND 4.0 | [Potamias et al., CVPR 2025](https://github.com/rolpotamias/WiLoR) |
| **TEASER** | No licence published upstream | [Liu et al., ICLR 2025](https://github.com/Pixel-Talk/TEASER) |
| **NLF** | MIT (code); check the model weights' terms | [Sárándi & Pons-Moll, NeurIPS 2024](https://github.com/isarandi/nlf) |

#

## Citations & Acknowledgements

VLT integrates several third-party models and methods. **If you use these components in your research, please cite the original papers.** VLT does not claim authorship of these models — it provides a unified interface to run them together.

### Sign Segmentation — [He et al., FG 2025](https://arxiv.org/abs/2504.08593)

The sign segmenter uses the Hands-On model for temporal sign boundary detection from hand pose features.

```bibtex
@inproceedings{he2025hands,
  title={Hands-On: Segmenting Individual Signs from Continuous Sequences},
  author={He, Low Jian and Walsh, Harry and Sincan, Ozge Mercanoglu and Bowden, Richard},
  booktitle={2025 IEEE 19th International Conference on Automatic Face and Gesture Recognition (FG)},
  pages={1--5},
  year={2025},
  organization={IEEE}
}
```

### Gloss Spotting — [Wong et al., ICCV 2025](https://arxiv.org/abs/2503.08529)

SignRep provides self-supervised sign language representations used for dictionary-based gloss matching.

```bibtex
@inproceedings{wong2025signrep,
  title={SignRep: Enhancing Self-Supervised Sign Representations},
  author={Wong, Ryan and Camgoz, Necati Cihan and Bowden, Richard},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={22804--22814},
  year={2025}
}
```

### Face Reconstruction — [Liu et al., ICLR 2025](https://arxiv.org/abs/2502.10982)

TEASER provides FLAME-based face parameter extraction (jaw pose, expression, eyelid) used for non-manual signal detection.

```bibtex
@article{liu2025teaser,
  title={TEASER: Token Enhanced Spatial Modeling for Expressions Reconstruction},
  author={Liu, Yunfei and Zhu, Lei and Lin, Lijian and Zhu, Ye and Zhang, Ailing and Li, Yu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025}
}
```

### Hand Reconstruction — [Potamias et al., CVPR 2025](https://arxiv.org/abs/2409.12259)

WiLoR provides end-to-end 3D hand localization and MANO parameter estimation from in-the-wild images.

```bibtex
@inproceedings{potamias2025wilor,
  title={WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild},
  author={Potamias, Rolandos Alexandros and Zhang, Jinglei and Deng, Jiankang and Zafeiriou, Stefanos},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2025}
}
```

### Body Pose — [Sárándi & Pons-Moll, NeurIPS 2024](https://arxiv.org/abs/2407.07532)

NLF estimates continuous 3D human body pose and shape (SMPL-X parameters, including eye gaze).

```bibtex
@inproceedings{sarandi2024nlf,
  title={Neural Localizer Fields for Continuous 3D Human Pose and Shape Estimation},
  author={S{\'a}r{\'a}ndi, Istv{\'a}n and Pons-Moll, Gerard},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024}
}
```

### Pose Estimation — [Jiang et al., 2023](https://arxiv.org/abs/2303.07399)

RTMPose provides real-time multi-person whole-body keypoint detection (133 COCO-WholeBody landmarks).

```bibtex
@article{jiang2023rtmpose,
  title={RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose},
  author={Jiang, Tao and Lu, Peng and Zhang, Li and Ma, Ningsheng and Han, Rui and Lyu, Chengqi and Li, Yining and Chen, Kai},
  journal={arXiv preprint arXiv:2303.07399},
  year={2023}
}
```
