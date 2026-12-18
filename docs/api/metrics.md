# Metrics Module

Evaluation metrics for sign language tasks.

## Overview

VLT provides metrics for three evaluation tasks:

| Task | Metrics | Use Case |
|------|---------|----------|
| **Translation** | BLEU, ROUGE, chrF, TER, METEOR, BLEURT, BERTScore, WER | Evaluate sign-to-text translation |
| **Production** | MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD, SSIM, PSNR, FID | Evaluate sign language generation (pose & video) |
| **Sign production (SOKE protocol)** | DTW-JPE, DTW-PA-JPE, MPJPE, ACCEL, FACEVPE, reconstruction MPJPE / MPVPE, SLT and Uni-Sign back-translation BLEU | Paper-comparable evaluation of SMPL-FX sign production |
| **Segmentation** | Boundary F1, IoU, frame accuracy, label P/R/F1, confusion matrix | Evaluate sign boundary detection |

### Dependency Tiers

Metrics are split into install groups to keep the base lightweight:

```bash
# Lightweight text metrics (sacrebleu, rouge-score) — no model downloads
pip install "visual-language-toolkit[metrics]"

# Neural metrics (BLEURT, BERTScore) — requires model downloads (~400MB+)
pip install "visual-language-toolkit[metrics-neural]"

# Video quality metrics (SSIM, PSNR, FID) — scikit-image + pytorch-fid
pip install "visual-language-toolkit[metrics-video]"
```

Production **pose** metrics (MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD) require only
numpy and scipy, which are core dependencies — no extra install needed.

The `translation_metrics` / `production_metrics` / `segmentation_metrics`
wrappers compute several metrics at once and accept a `metrics=[...]` selector;
to add a metric see [Extending VLT](../extending.md).

```python
from vlt.metrics import translation_metrics, production_metrics, segmentation_metrics

results = translation_metrics(predictions, references,
                              metrics=["bleu4", "rouge_l", "chrf", "ter", "meteor"])
```

!!! note "First-time setup"
    METEOR needs WordNet (`python -m nltk.downloader wordnet omw-1.4`). BERTScore,
    BLEURT, and FID download pretrained models on first use.

---

## Translation Metrics

Functions take `(predictions: list[str], references: list[str], ...)` and return
a score. Pose metrics below take numpy arrays of shape `(T, N, C)` (single frames
`(N, C)` also accepted); NaN-valued joints are masked automatically.

::: vlt.metrics.translation
    options:
      members:
        - translation_metrics
        - bleu_score
        - rouge_score
        - chrf_score
        - ter_score
        - meteor_score
        - bert_score_metric
        - bleurt_score
        - wer

---

## Production Metrics

Pose comparison metrics for skeleton outputs and video-quality metrics for
rendered outputs.

::: vlt.metrics.production
    options:
      members:
        - production_metrics
        - mpjpe
        - pa_mpjpe
        - pck
        - dtw_mje
        - ape
        - fgd
        - ssim
        - ssim_video
        - psnr
        - psnr_video
        - fid

### Back-translation

::: vlt.metrics.backtranslation.scoring

---

## Sign Production Evaluation (SOKE protocol)

Inputs, protocols and model files: [Evaluating Sign Production](../tutorials/production_eval.md).

::: vlt.metrics.sign_production
::: vlt.metrics.dtw
::: vlt.metrics.smplfx_features
::: vlt.metrics.body_adapters
::: vlt.metrics.face
::: vlt.metrics.reconstruction
::: vlt.metrics.backtranslation.slt

::: vlt.metrics.siclip
    options:
      filters: ["!^_", "!^[A-Z]"]

::: vlt.metrics.backtranslation.unisign
    options:
      members:
        - load_kit
        - build_kit
        - UniSignBackTranslator
        - back_translate
        - score_back_translations

---

## Segmentation Metrics

::: vlt.metrics.segmentation
    options:
      members:
        - segmentation_metrics
        - comprehensive_segmentation_metrics
        - boundary_f1
        - boundary_f1_multi_tolerance
        - segment_iou
        - per_segment_iou
        - frame_accuracy
        - label_accuracy
        - over_segmentation_rate
        - under_segmentation_rate
        - per_class_metrics
        - confusion_matrix
        - segmentation_summary

---

## Metric Reference

### Translation

| Metric | Key | Range | Best | Dep | Description |
|--------|-----|-------|------|-----|-------------|
| **BLEU-1…4** | `bleu1`–`bleu4` | 0-100 | Higher | `metrics` | n-gram precision with brevity penalty (BLEU-4 standard) |
| **ROUGE-L** | `rouge_l` | 0-1 | Higher | `metrics` | Longest common subsequence F1 |
| **chrF/chrF++** | `chrf` | 0-100 | Higher | `metrics` | Character n-gram F-score |
| **TER** | `ter` | 0-100+ | Lower | `metrics` | Translation Edit Rate |
| **METEOR** | `meteor` | 0-1 | Higher | core | Synonym-aware unigram matching (WordNet) |
| **WER** | — | 0-inf | Lower | core | Word Error Rate |
| **BLEURT** | `bleurt` | ~0-1 | Higher | `metrics-neural` | Learned BERT-based metric |
| **BERTScore** | `bertscore` | 0-1 | Higher | `metrics-neural` | Contextual embedding similarity |

!!! tip "Interpreting BLEU-4"
    - **> 40**: Near human quality (rare for SLT)
    - **20-40**: Good translation quality
    - **10-20**: Understandable but imperfect
    - **< 10**: Poor quality

### Production — Pose

| Metric | Key | Range | Best | Dep | Description |
|--------|-----|-------|------|-----|-------------|
| **MPJPE** | `mpjpe` | 0-inf | Lower | core | Mean Per Joint Position Error (L2) |
| **PA-MPJPE** | `pa_mpjpe` | 0-inf | Lower | core | Procrustes-Aligned MPJPE |
| **PCK** | `pck` | 0-1 | Higher | core | Percentage of Correct Keypoints within threshold |
| **DTW-MJE** | `dtw_mje` | 0-inf | Lower | core | DTW-aligned Mean Joint Error |
| **APE** | `ape_mean` | 0-inf | Lower | core | Average Position Error (per-frame mean) |
| **FGD** | — | 0-inf | Lower | core | Frechet Gesture Distance (corpus-level) |

### Production — Video

| Metric | Range | Best | Dep | Description |
|--------|-------|------|-----|-------------|
| **SSIM** | 0-1 | Higher | `metrics-video` | Structural Similarity Index |
| **PSNR** | 0-inf dB | Higher | `metrics-video` | Peak Signal-to-Noise Ratio |
| **FID** | 0-inf | Lower | `metrics-video` | Frechet Inception Distance |

### Segmentation

A boundary is a true positive if it falls within `tolerance_sec` of a reference
boundary.

| Metric | Range | Best | Description |
|--------|-------|------|-------------|
| **Boundary P/R/F1** | 0-1 | Higher | Precision/recall/F1 of detected boundaries |
| **Mean IoU** | 0-1 | Higher | Average overlap of matched segment pairs |
| **Frame Accuracy** | 0-1 | Higher | Per-frame classification accuracy |

---

## CLI Usage

```bash
vlt evaluate predictions.eaf references.eaf --task segmentation --tolerance 0.1
vlt evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf -m ter -m meteor
vlt evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck --pck-threshold 0.1
```
