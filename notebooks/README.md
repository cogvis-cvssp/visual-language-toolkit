# SLTK Notebooks

Interactive tutorials for the Sign Language Toolkit — from raw video to multi-tier ELAN annotation files.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 01 | [Pose Extraction](01_pose_extraction.ipynb) | Extract 3D poses with WiLoR (hands), NLF (body), TEASER (face) |
| 02 | [Segmentation & Spotting](02_segmentation_and_spotting.ipynb) | Detect sign boundaries, match segments to a gloss dictionary |
| 03 | [NMS & ELAN](03_nms_and_elan.ipynb) | Detect non-manual signals, build multi-tier ELAN files |
| 04 | [Evaluation Metrics](04_evaluation_metrics.ipynb) | Translation, production (pose & video), and segmentation metrics |

## Prerequisites

```bash
pip install "signlangtk[wilor,nlf,teaser]"
pip install jupyter
```

A CUDA GPU with at least 4 GB VRAM is required for extraction. Model weights (~3.5 GB total) are downloaded from HuggingFace Hub on first use.

## Pipeline Overview

```
Video (.mp4)
    │
    ├── WiLoR  ──► 3D hand keypoints + MANO rotations  (notebook 01)
    ├── NLF    ──► 55 SMPL-X joints + body params       (notebook 01)
    ├── TEASER ──► FLAME face parameters                 (notebook 01)
    │
    ├── Segmenter ──► Sign boundaries (from WiLoR)       (notebook 02)
    ├── SignRep   ──► Gloss spotting (dictionary match)   (notebook 02)
    ├── NMS       ──► Blinks, nods, mouth, gaze           (notebook 03)
    │
    ├── All results ► Multi-tier ELAN file (.eaf)         (notebook 03)
    │
    └── Evaluation ► Translation, production, segmentation metrics (notebook 04)
```
