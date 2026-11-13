# API Reference

Complete API reference for the Visual Language Toolkit (VLT).

## Architecture Overview

VLT is organized into modules that can be used independently or chained together:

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
│  │ Segmenta-   │  │ Embedding   │  │ NMS         │  │ Metrics     │        │
│  │  tion,      │  │ (SignRep,   │  │ (blinks,    │  │ (BLEU, WER, │        │
│  │  Indexing   │  │  spotting)  │  │  nods...)   │  │  MPJPE...)  │        │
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
| **Index detection** | `indexing` → `io.elan_roundtrip` | Classify segments as index (pointing) or lexical from NLF + WiLoR poses |
| **Gloss spotting** | `embedding` | Match segments to a dictionary of known signs |
| **NMS detection** | `nms` | Detect blinks, nods, shakes, mouth movements |
| **ELAN generation** | `io.elan_roundtrip` | Build multi-tier annotation files |
| **Visualization** | `visualization` | Skeleton and mesh overlay rendering |
| **Dataset exploration** | `data.datasets` | Load WLASL, BSLCP, How2Sign, and more |

## Module Reference

### Extraction & Cropping

| Module | Description |
|--------|-------------|
| [`vlt.extraction.wilor`](extraction.md) | WiLoR — 3D hand keypoints + MANO rotations |
| [`vlt.extraction.nlf`](extraction.md) | NLF — Full-body SMPL-X pose |
| [`vlt.extraction.teaser`](extraction.md) | TEASER — FLAME face parameters |
| [`vlt.extraction.mediapipe`](extraction.md) | MediaPipe — Holistic (body, hands, face) |
| [`vlt.extraction.rtmpose`](extraction.md#rtmpose-extractor) | RTMPose — Multi-person COCO-WholeBody (experimental, not registered) |
| [`vlt.cropping`](cropping.md) | GPU-accelerated ROI cropping (lips, hands, generic) |

### Segmentation, Indexing & NMS

| Module | Description |
|--------|-------------|
| [`vlt.segmentation`](segmentation.md) | Automatic sign boundary detection |
| [`vlt.indexing`](indexing.md) | Index (pointing) vs lexical sign classification (IPN) |
| [`vlt.nms`](nms.md) | Non-manual signal detection (blinks, nods, gaze, ...) |

### Embedding

| Module | Description |
|--------|-------------|
| [`vlt.embedding.signrep`](embedding.md) | SignRep video embeddings |
| [`vlt.embedding.pipeline`](embedding.md) | Gloss spotting pipeline |

### Processing & Visualization

| Module | Description |
|--------|-------------|
| [`vlt.processing.normalization`](processing.md) | Pose normalization |
| [`vlt.processing.features`](processing.md) | Feature computation (angles, HaMeR) |
| [`vlt.visualization`](visualization.md) | Skeleton and mesh overlay rendering |

### I/O

| Module | Description |
|--------|-------------|
| [`vlt.io.elan`](io.md) | Read/write ELAN (.eaf) files |
| [`vlt.io.elan_roundtrip`](io.md) | XML-preserving ELAN document class |
| [`vlt.io.detections`](io.md#unified-detection-schema) | Canonical dense detection schema — `load_detections` / `DetectionSequence` |
| [`vlt.io.h5`](io.md) | Lower-level HDF5 `PoseSequence` handling |

### Datasets

| Module | Description |
|--------|-------------|
| [`vlt.data.datasets`](../datasets/overview.md) | Dataset loaders |

### Metrics & Other

| Module | Description |
|--------|-------------|
| [`vlt.metrics`](metrics.md) | Evaluation metrics (IoU, BLEU, WER, MPJPE, ...) |
| [`vlt.cli`](cli.md) | Command-line interface |

---

## Quick Import Guide

```python
# Core data structures
from vlt.data.core import PoseSequence, Segment, SegmentList, Sample

# Dataset loading
from vlt.data.datasets import get_dataset, list_datasets, WLASLDataset

# Pose extraction
from vlt.extraction.wilor import WiLoRExtractor, WiLoRConfig
from vlt.extraction.nlf import NLFExtractor, NLFConfig
from vlt.extraction.teaser import TeaserExtractor, TeaserConfig
from vlt.extraction.mediapipe import MediaPipeExtractor, MediaPipeConfig

# ROI cropping (lips, hands, generic)
from vlt.cropping import crop_lips_from_video, crop_roi_batched, LipCropConfig

# Segmentation
from vlt.segmentation import get_segmenter, save_predictions, OutputFormat
from vlt.segmentation.postprocess import extract_segments

# Index detection (needs visual-language-toolkit[indexing])
from vlt.indexing import get_index_detector, VideoPoses

# NMS detection
from vlt.nms import get_nms_detector, NMSConfig

# Embedding / Spotting
from vlt.embedding import get_embedder, get_spotter

# I/O
from vlt.io.elan import read_eaf, write_eaf
from vlt.io.elan_roundtrip import ElanDocument
from vlt.io.h5 import load_poses_h5

# Processing
from vlt.processing.features import compute_hamer_features
from vlt.processing.normalization import normalize_poses

# Visualization
from vlt.visualization import generate_overlay_video, render_frame
```
