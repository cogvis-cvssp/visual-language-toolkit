# SLTK Notebooks

Interactive tutorials for the Sign Language Toolkit — from raw video to multi-tier ELAN annotation files.

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 01 | [Pose Extraction](01_pose_extraction.ipynb) | Extract 3D poses with WiLoR (hands), NLF (body), TEASER (face) |
| 02 | [Segmentation & Spotting](02_segmentation_and_spotting.ipynb) | Detect sign boundaries, match segments to a gloss dictionary |
| 03 | [NMS & ELAN](03_nms_and_elan.ipynb) | Detect non-manual signals, build multi-tier ELAN files |
| 04 | [Evaluation Metrics](04_evaluation_metrics.ipynb) | Translation, production (pose & video), and segmentation metrics |
| 05 | [ROI & Lip Cropping](05_roi_and_lip_cropping.ipynb) | GPU-accelerated region-of-interest and lip/mouth cropping |
| 06 | [Datasets & Data Loading](06_datasets_and_dataloading.ipynb) | Unified loaders for 10 sign language datasets across 5 languages |
| 07 | [Corpus Database](07_corpus_database.ipynb) | SQLite corpus database — ingest ELAN files, query glosses, concordance |
| 08 | [Linguistics & Phonology](08_linguistics_and_phonology.ipynb) | Phonological analysis, minimal pairs, inter-rater reliability |
| 09 | [Glossing & Vocabulary](09_glossing_and_vocabulary.ipynb) | Build gloss vocabularies for model training, encode/decode |
| 10 | [Visualization & Overlay](10_visualization_and_overlay.ipynb) | Skeleton and mesh overlay rendering on video frames |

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
    ├── Cropping ► Lip/hand/ROI crops for data loading   (notebook 05)
    │
    ├── Segmenter ──► Sign boundaries (from WiLoR)       (notebook 02)
    ├── SignRep   ──► Gloss spotting (dictionary match)   (notebook 02)
    ├── NMS       ──► Blinks, nods, mouth, gaze           (notebook 03)
    │
    ├── All results ► Multi-tier ELAN file (.eaf)         (notebook 03)
    ├── Corpus DB  ► SQLite ingest + concordance          (notebook 07)
    ├── Linguistics► Phonology, minimal pairs, reliability (notebook 08)
    ├── Glossing   ► Vocabulary management for training    (notebook 09)
    ├── Overlay    ► Skeleton/mesh visualization            (notebook 10)
    │
    ├── Evaluation ► Translation, production, segmentation metrics (notebook 04)
    └── Datasets   ► 10 datasets, 5 languages              (notebook 06)
```
