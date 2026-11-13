# VLT Notebooks

Interactive tutorials for the Visual Language Toolkit — from raw video to multi-tier ELAN annotation files.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 00 | [Foundations & Core Data Contracts](00_foundations.ipynb) | **Start here.** `PoseSequence`/`Segment`/`SegmentList`/`Sample`, the H5 schemas, the extractor contract, the `VLTError` hierarchy, and the weights/env-var table — the vocabulary every other notebook uses |
| 01 | [Pose Extraction](01_pose_extraction.ipynb) | Extract 3D poses with WiLoR (hands), NLF (body), TEASER (face), plus the MediaPipe CPU baseline |
| 02 | [Segmentation & Spotting](02_segmentation_and_spotting.ipynb) | Detect sign boundaries, match segments to a gloss dictionary |
| 03 | [NMS & ELAN](03_nms_and_elan.ipynb) | Detect non-manual signals, build multi-tier ELAN files |
| 04 | [Evaluation Metrics](04_evaluation_metrics.ipynb) | Translation, production (pose & video), and segmentation metrics |
| 05 | [ROI & Lip Cropping](05_roi_and_lip_cropping.ipynb) | GPU-accelerated region-of-interest and lip/mouth cropping |
| 06 | [Datasets & Data Loading](06_datasets_and_dataloading.ipynb) | Dataset registry/loaders, pose I/O & format conversion, annotation conversion, corpus stats |
| 07 | [Visualization & Overlay](07_visualization_and_overlay.ipynb) | 2D skeleton drawing + 3D mesh overlay rendering and full-video overlay export |
| 08 | [Pose Processing & Features](08_pose_processing.ipynb) | Normalization, velocity/acceleration, angle features, rotation conversions, feature I/O |
| 09 | [CLI & Full Pipeline](09_cli_and_pipeline.ipynb) | The `vlt` command-line interface end-to-end: extract → segment → NMS → ELAN |
| 10 | [Extending VLT](10_extending_vlt.ipynb) | Add your own **segmenter**, **spotter**, extractor, dataset, metric, pose format, NMS detector, drawer, or CLI command — runnable, CPU-only worked examples |

> **New here?** Read **[00 — Foundations](00_foundations.ipynb)** first (CPU-only, ~1 min): it
> introduces the four core data types and the H5 schemas that every other notebook builds on.
> Want to extend the toolkit? Jump to **[10 — Extending VLT](10_extending_vlt.ipynb)**.

> **Corpus database, phonological analysis, and gloss-vocabulary tooling** now live in
> the separate [`rag-corpus`](https://github.com/) repository. VLT focuses on the
> video → pose → annotation pipeline; downstream linguistic corpus analysis is handled there.

## Prerequisites

```bash
pip install "visual-language-toolkit[wilor,nlf,teaser]==1.0.0b1"
pip install jupyter
```

A CUDA GPU with at least 4 GB VRAM is required for extraction. Model weights (~3.5 GB total) are downloaded from HuggingFace Hub on first use.

## Pipeline Overview

```
 Foundations: core data types + H5 schemas + extractor contract   (notebook 00)
    │
Video (.mp4)
    │
    ├── WiLoR  ──► 3D hand keypoints + MANO rotations  (notebook 01)
    ├── NLF    ──► 55 SMPL-X joints + body params       (notebook 01)
    ├── TEASER ──► FLAME face parameters                 (notebook 01)
    ├── Cropping ► Lip/hand/ROI crops for data loading   (notebook 05)
    ├── Processing ► Normalize, velocity, angles, 6D rot  (notebook 08)
    │
    ├── Segmenter ──► Sign boundaries (from WiLoR)       (notebook 02)
    ├── SignRep   ──► Gloss spotting (dictionary match)   (notebook 02)
    ├── NMS       ──► Blinks, nods, mouth, gaze           (notebook 03)
    │
    ├── All results ► Multi-tier ELAN file (.eaf)         (notebook 03)
    ├── Overlay    ► Skeleton / 3D mesh visualization      (notebook 07)
    │
    ├── Evaluation ► Translation, production, segmentation metrics (notebook 04)
    ├── Datasets   ► Loaders, pose I/O, conversion         (notebook 06)
    └── CLI        ► One command: video → ELAN             (notebook 09)
    │
 Extending: add your own segmenter / spotter / extractor / metric / …  (notebook 10)
```

> Notebooks 01–09 run end-to-end against the bundled `sample-data/` on a single CUDA GPU;
> the outputs committed here were produced by an actual run, and model weights download on
> first use. Notebooks **00** (Foundations) and **10** (Extending) are **CPU-only** and need
> no weights.
