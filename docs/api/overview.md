# API Reference

Complete API reference for the Sign Language Toolkit (SLTK).

## Architecture Overview

SLTK is organized into modules that can be used independently or chained together:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              DATA SOURCES                                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   Videos    │  │  Datasets   │  │ ELAN Files  │  │  H5 Poses   │        │
│  │  (.mp4)     │  │  (WLASL,    │  │   (.eaf)    │  │   (.h5)     │        │
│  │             │  │   BSLCP...) │  │             │  │             │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                              EXTRACTION / I/O                                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ WiLoR       │  │   Dataset   │  │  read_eaf() │  │ load_h5()   │        │
│  │ NLF/TEASER  │  │   Loaders   │  │ write_eaf() │  │ save_h5()   │        │
│  │ MediaPipe   │  │             │  │             │  │             │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CORE DATA STRUCTURES                               │
│           ┌──────────────────────────────────────────────────┐              │
│           │  PoseSequence (T, N, C)  │  Segment  │  Sample   │              │
│           └──────────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          ANALYSIS & TASKS                                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │ Segmenta-   │  │ Embedding   │  │ NMS         │  │ Linguistic  │        │
│  │   tion      │  │ (SignRep,   │  │ (blinks,    │  │ (KWIC,      │        │
│  │             │  │  spotting)  │  │  nods...)   │  │  n-grams)   │        │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          OUTPUT                                              │
│           ┌──────────────────────────────────────────────────┐              │
│           │  Multi-tier ELAN files (.eaf)                     │              │
│           └──────────────────────────────────────────────────┘              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Common Workflows

| Task | Modules Used | Description |
|------|--------------|-------------|
| **Pose extraction** | `extraction` → `io.h5` | Extract hand/body/face poses from video, save to H5 |
| **ROI cropping** | `cropping` | Crop lips, hands, or other regions from video frames |
| **Sign segmentation** | `segmentation` → `io.elan` | Detect sign boundaries from WiLoR features |
| **Gloss spotting** | `embedding.pipeline` | Match segments to a dictionary of known signs |
| **NMS detection** | `nms.runner` | Detect blinks, nods, shakes, mouth movements |
| **ELAN generation** | `io.elan_roundtrip` | Build multi-tier annotation files |
| **Corpus queries** | `db.corpus` | SQLite corpus database with FTS5 search |
| **Linguistic analysis** | `analysis`, `linguistics` | Concordance, phonology, reliability |
| **Gloss management** | `glossing` | Vocabulary encoding/decoding for model training |
| **Visualization** | `visualization` | Skeleton and mesh overlay rendering |
| **Dataset exploration** | `data.datasets` | Load WLASL, BSLCP, How2Sign, and more |

## Module Reference

### Extraction & Cropping

| Module | Description |
|--------|-------------|
| [`sltk.extraction.wilor`](extraction.md) | WiLoR — 3D hand keypoints + MANO rotations |
| [`sltk.extraction.nlf`](extraction.md) | NLF — Full-body SMPL-X pose |
| [`sltk.extraction.teaser`](extraction.md) | TEASER — FLAME face parameters |
| [`sltk.extraction.mediapipe`](extraction.md) | MediaPipe — Holistic (body, hands, face) |
| [`sltk.extraction.rtmpose`](extraction.md) | RTMPose — Multi-person COCO-WholeBody |
| [`sltk.cropping`](cropping.md) | GPU-accelerated ROI cropping (lips, hands, generic) |

### Segmentation & NMS

| Module | Description |
|--------|-------------|
| [`sltk.segmentation`](segmentation.md) | Automatic sign boundary detection |
| [`sltk.nms`](nms.md) | Non-manual signal detection (blinks, nods, gaze, ...) |

### Embedding

| Module | Description |
|--------|-------------|
| [`sltk.embedding.signrep`](embedding.md) | SignRep video embeddings |
| [`sltk.embedding.pipeline`](embedding.md) | Gloss spotting pipeline |

### Processing & Visualization

| Module | Description |
|--------|-------------|
| [`sltk.processing.normalization`](processing.md) | Pose normalization |
| [`sltk.processing.features`](processing.md) | Feature computation (angles, HaMeR) |
| [`sltk.visualization`](visualization.md) | Skeleton and mesh overlay rendering |

### I/O & Corpus

| Module | Description |
|--------|-------------|
| [`sltk.io.elan`](io.md) | Read/write ELAN (.eaf) files |
| [`sltk.io.elan_roundtrip`](io.md) | XML-preserving ELAN document class |
| [`sltk.io.h5`](io.md) | HDF5 pose file handling |
| [`sltk.db`](corpus.md) | SQLite corpus database per workspace |

### Analysis & Linguistics

| Module | Description |
|--------|-------------|
| [`sltk.analysis`](analysis.md) | Concordance, n-grams, co-occurrence |
| [`sltk.linguistics`](linguistics.md) | Phonology, NMS analysis, inter-rater reliability |
| [`sltk.glossing`](glossing.md) | Vocabulary management and gloss utilities |
| [`sltk.data.datasets`](../datasets/overview.md) | Dataset loaders |

### Metrics & Other

| Module | Description |
|--------|-------------|
| [`sltk.metrics`](metrics.md) | Evaluation metrics (IoU, BLEU, WER, MPJPE, ...) |
| [`sltk.cli`](cli.md) | Command-line interface |
| [`sltk.api`](rest-api.md) | REST API server |

---

## Quick Import Guide

```python
# Core data structures
from sltk.data.core import PoseSequence, Segment, SegmentList, Sample

# Dataset loading
from sltk.data.datasets import get_dataset, list_datasets, WLASLDataset

# Pose extraction
from sltk.extraction.wilor import WiLoRExtractor, WiLoRConfig
from sltk.extraction.nlf import NLFExtractor, NLFConfig
from sltk.extraction.teaser import TeaserExtractor, TeaserConfig
from sltk.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

# ROI cropping (lips, hands, generic)
from sltk.cropping import crop_lips_from_video, crop_roi_batched, LipCropConfig

# Segmentation
from sltk.segmentation.runner import segment_h5, get_runner
from sltk.segmentation.h5_loader import h5_to_features
from sltk.segmentation.postprocess import extract_segments

# NMS detection
from sltk.nms.runner import detect_nms

# Embedding / Spotting
from sltk.embedding.pipeline import SignRepPipeline
from sltk.embedding.signrep import SignRepEmbedder

# I/O
from sltk.io.elan import read_eaf, write_eaf
from sltk.io.elan_roundtrip import ElanDocument
from sltk.io.h5 import load_poses_h5

# Corpus database
from sltk.db import CorpusDB

# Analysis
from sltk.analysis import build_concordance, analyze_cooccurrence, lexical_statistics

# Linguistics
from sltk.linguistics import phonological_distance, cohens_kappa, analyze_nms_scope

# Glossing
from sltk.glossing import Vocabulary, normalize_gloss, gloss_category

# Processing
from sltk.processing.features import compute_hamer_features
from sltk.processing.normalization import normalize_poses

# Visualization
from sltk.visualization import generate_overlay_video, render_frame
```

---

## REST API

Start the API server:

```bash
uvicorn sltk.api.main:app --port 8000
```

Access interactive documentation at `http://localhost:8000/docs`.

See [REST API Reference](rest-api.md) for endpoint details.
