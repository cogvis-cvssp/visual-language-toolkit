# Metrics Module

Evaluation metrics for sign language tasks.

## Overview

SLTK provides metrics for three evaluation tasks:

| Task | Metrics | Use Case |
|------|---------|----------|
| **Translation** | BLEU, ROUGE, chrF, TER, METEOR, BLEURT, BERTScore, WER | Evaluate sign-to-text translation |
| **Production** | MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD, SSIM, PSNR, FID | Evaluate sign language generation (pose & video) |
| **Segmentation** | Boundary F1, IoU, frame accuracy, label P/R/F1, confusion matrix | Evaluate sign boundary detection |

### Dependency Tiers

Metrics are split into install groups to keep the base lightweight:

```bash
# Lightweight text metrics (sacrebleu, rouge-score) — no model downloads
pip install "signlangtk[metrics]"

# Neural metrics (BLEURT, BERTScore) — requires model downloads (~400MB+)
pip install "signlangtk[metrics-neural]"

# Video quality metrics (SSIM, PSNR, FID) — scikit-image + pytorch-fid
pip install "signlangtk[metrics-video]"
```

Production **pose** metrics (MPJPE, PA-MPJPE, PCK, DTW-MJE, APE, FGD) require only numpy and scipy, which are core dependencies — no extra install needed.

---

## Translation Metrics

### Full Evaluation

```python
from sltk.metrics import translation_metrics

predictions = ["hello world", "how are you"]
references = ["hello there", "how are you doing"]

# Default metrics (BLEU-1 through BLEU-4 + ROUGE-L)
results = translation_metrics(predictions, references)

# Select specific metrics (new metrics are opt-in)
results = translation_metrics(
    predictions,
    references,
    metrics=["bleu4", "rouge_l", "chrf", "ter", "meteor"],
)

print(f"BLEU-4: {results['bleu4']:.1f}")
print(f"ROUGE-L: {results['rouge_l']:.3f}")
print(f"chrF++: {results['chrf']:.1f}")
print(f"TER: {results['ter']:.1f}")
print(f"METEOR: {results['meteor']:.3f}")
```

**Expected output:**
```
BLEU-4: 24.2
ROUGE-L: 0.571
chrF++: 45.3
TER: 50.0
METEOR: 0.612
```

!!! tip "Interpreting BLEU scores"
    - **BLEU-4 > 40**: Near human quality (rare for SLT)
    - **BLEU-4 20-40**: Good translation quality
    - **BLEU-4 10-20**: Understandable but imperfect
    - **BLEU-4 < 10**: Poor quality, may need improvement

### BLEU Score

```python
from sltk.metrics import bleu_score

# BLEU-4 (default)
score = bleu_score(predictions, references, n=4)
print(f"BLEU-4: {score:.1f}")

# BLEU-1 (unigrams only)
score = bleu_score(predictions, references, n=1)
print(f"BLEU-1: {score:.1f}")
```

### ROUGE Score

```python
from sltk.metrics import rouge_score

# ROUGE-L (longest common subsequence)
score = rouge_score(predictions, references, variant="rougeL")
print(f"ROUGE-L: {score:.3f}")
```

### chrF / chrF++

Character n-gram F-score. Robust to morphological variation and tokenization differences.

```python
from sltk.metrics import chrf_score

# chrF++ (default: word_order=2)
score = chrf_score(predictions, references)
print(f"chrF++: {score:.1f}")

# chrF (character-only, no word n-grams)
score = chrf_score(predictions, references, word_order=0)
print(f"chrF: {score:.1f}")
```

### TER (Translation Edit Rate)

Minimum number of edits (insertions, deletions, substitutions, shifts) to transform the prediction into the reference, normalized by reference length.

```python
from sltk.metrics import ter_score

score = ter_score(predictions, references)
print(f"TER: {score:.1f}")  # Lower is better
```

### METEOR

Synonym-aware unigram matching using WordNet. Captures paraphrases better than BLEU.

```python
from sltk.metrics.translation import meteor_score

score = meteor_score(predictions, references)
print(f"METEOR: {score:.3f}")
```

!!! note "First-time setup"
    METEOR requires WordNet data (~50 MB). Download once:
    ```bash
    python -m nltk.downloader wordnet omw-1.4
    ```

### BERTScore

Contextual embedding similarity using a pretrained language model. Correlates well with human judgments.

```python
from sltk.metrics.translation import bert_score_metric

score = bert_score_metric(predictions, references)
print(f"BERTScore F1: {score:.3f}")

# Custom model (default: microsoft/deberta-xlarge-mnli)
score = bert_score_metric(
    predictions, references,
    model_type="bert-base-uncased",
    batch_size=32,
)
```

!!! warning "Model download"
    BERTScore downloads a pretrained model (~400 MB) on first use.
    Install with: `pip install "signlangtk[metrics-neural]"`

### Word Error Rate

```python
from sltk.metrics.translation import wer

error_rate = wer(predictions, references)
print(f"WER: {error_rate:.3f}")  # Lower is better
```

### BLEURT

Learned evaluation metric based on BERT. Model downloads automatically from HuggingFace Hub.

```python
from sltk.metrics import bleurt_score

score = bleurt_score(predictions, references)
print(f"BLEURT: {score:.3f}")
```

---

## Production Metrics

Metrics for evaluating sign language production (generation) systems. Includes pose comparison metrics for skeleton outputs and video quality metrics for rendered outputs.

### Pose Metrics

All pose functions accept numpy arrays of shape `(T, N, C)` where T=frames, N=keypoints, C=coordinates. Single frames `(N, C)` are also accepted. NaN values are automatically masked (invalid/occluded joints).

#### MPJPE (Mean Per Joint Position Error)

The standard metric for 3D pose evaluation. Computes mean L2 distance between predicted and reference joint positions.

```python
from sltk.metrics import mpjpe
import numpy as np

pred = np.random.randn(100, 21, 3)  # 100 frames, 21 hand joints, 3D
ref = np.random.randn(100, 21, 3)

error = mpjpe(pred, ref)
print(f"MPJPE: {error:.4f}")

# With per-joint weights (e.g., weight fingertips higher)
weights = np.ones(21)
weights[4::4] = 2.0  # fingertips
error = mpjpe(pred, ref, joint_weights=weights)
```

#### PA-MPJPE (Procrustes-Aligned MPJPE)

Removes global rotation, translation, and scale via Procrustes alignment before computing MPJPE. Useful when absolute positioning is not meaningful.

```python
from sltk.metrics import pa_mpjpe

error = pa_mpjpe(pred, ref)
print(f"PA-MPJPE: {error:.4f}")  # Always <= MPJPE
```

#### PCK (Percentage of Correct Keypoints)

Fraction of keypoints within a distance threshold.

```python
from sltk.metrics import pck

score = pck(pred, ref, threshold=0.05)
print(f"PCK@0.05: {score:.3f}")  # 0-1, higher is better
```

#### DTW-MJE (Dynamic Time Warping Mean Joint Error)

Handles different-length sequences by aligning them with Dynamic Time Warping before computing mean joint error. Robust to temporal shifts.

```python
from sltk.metrics import dtw_mje

pred_short = np.random.randn(80, 21, 3)
ref_long = np.random.randn(100, 21, 3)
error = dtw_mje(pred_short, ref_long)
print(f"DTW-MJE: {error:.4f}")
```

#### APE (Average Position Error)

Returns per-frame errors instead of a single scalar. Useful for identifying problematic frames.

```python
from sltk.metrics import ape

errors = ape(pred, ref)  # shape (T,)
print(f"Mean APE: {errors.mean():.4f}")
print(f"Max APE: {errors.max():.4f}")
print(f"Worst frame: {errors.argmax()}")
```

#### FGD (Frechet Gesture Distance)

Corpus-level metric analogous to FID but for pose sequences. Compares distributions of motion statistics between generated and reference sets.

```python
from sltk.metrics import fgd

# Inputs are lists of pose sequences
pred_seqs = [np.random.randn(50, 21, 3) for _ in range(100)]
ref_seqs = [np.random.randn(50, 21, 3) for _ in range(100)]

score = fgd(pred_seqs, ref_seqs)
print(f"FGD: {score:.2f}")  # Lower is better
```

### Production Metrics Wrapper

Compute multiple pose metrics at once:

```python
from sltk.metrics import production_metrics

results = production_metrics(
    pred, ref,
    metrics=["mpjpe", "pa_mpjpe", "pck", "dtw_mje", "ape_mean"],
    pck_threshold=0.05,
    joint_weights=weights,
)

for name, value in results.items():
    print(f"  {name}: {value:.4f}")
```

Default metrics (when `metrics=None`): `["mpjpe", "pa_mpjpe", "pck"]`.

The wrapper also accepts `PoseSequence` objects directly:

```python
from sltk.data.core import PoseSequence

pred_seq = PoseSequence.load("predicted.h5")
ref_seq = PoseSequence.load("reference.h5")
results = production_metrics(pred_seq, ref_seq)
```

### Video Quality Metrics

For evaluating rendered sign language video output.

#### SSIM (Structural Similarity Index)

```python
from sltk.metrics import ssim, ssim_video

# Single image pair
score = ssim(image1, image2)
print(f"SSIM: {score:.3f}")  # 0-1, higher is better

# Full video (mean SSIM over frames)
score = ssim_video(frames1, frames2)
print(f"Mean SSIM: {score:.3f}")
```

#### PSNR (Peak Signal-to-Noise Ratio)

```python
from sltk.metrics import psnr, psnr_video

score = psnr(image1, image2)
print(f"PSNR: {score:.1f} dB")  # Higher is better

score = psnr_video(frames1, frames2)
print(f"Mean PSNR: {score:.1f} dB")
```

#### FID (Frechet Inception Distance)

Compares distributions of generated and reference images using Inception v3 features.

```python
from sltk.metrics import fid

score = fid("generated_frames/", "reference_frames/", device="cuda")
print(f"FID: {score:.1f}")  # Lower is better
```

!!! note "FID setup"
    FID requires `pytorch-fid` and downloads the Inception v3 model on first use.
    Install with: `pip install "signlangtk[metrics-video]"`

---

## Segmentation Metrics

### Full Evaluation

```python
from sltk.metrics import segmentation_metrics
from sltk.io import read_eaf

# Load predictions and references
predictions = read_eaf("predicted.eaf")
references = read_eaf("ground_truth.eaf")

# Compute metrics
results = segmentation_metrics(
    predictions,
    references,
    tolerance_sec=0.1,  # 100ms boundary tolerance
)

print(f"Boundary Precision: {results['boundary_precision']:.3f}")
print(f"Boundary Recall: {results['boundary_recall']:.3f}")
print(f"Boundary F1: {results['boundary_f1']:.3f}")
print(f"Mean IoU: {results['mean_iou']:.3f}")
```

**Expected output:**
```
Boundary Precision: 0.847
Boundary Recall: 0.812
Boundary F1: 0.829
Mean IoU: 0.723
```

!!! tip "Interpreting scores"
    - **F1 > 0.8**: Excellent boundary detection
    - **F1 0.6-0.8**: Good, typical for automatic systems
    - **F1 < 0.6**: May need model improvement or tolerance adjustment

### Boundary F1

Evaluate boundary detection accuracy:

```python
from sltk.metrics import boundary_f1

# F1 score for boundary detection
f1 = boundary_f1(
    predictions,
    references,
    tolerance_sec=0.1,  # Boundaries within 100ms are "correct"
)
print(f"Boundary F1: {f1:.3f}")
```

### Segment IoU

Measure overlap between predicted and ground truth segments:

```python
from sltk.metrics import segment_iou

# Mean IoU of matched segments
iou = segment_iou(
    predictions,
    references,
    match_labels=False,  # Set True to require label match
)
print(f"Mean IoU: {iou:.3f}")
```

### Frame Accuracy

Evaluate frame-level classification:

```python
from sltk.metrics.segmentation import frame_accuracy

accuracy = frame_accuracy(
    predictions,
    references,
    fps=25.0,
    total_frames=2500,
)
print(f"Frame Accuracy: {accuracy:.3f}")
```

---

## Batch Evaluation

### Evaluate Multiple Files

```python
from pathlib import Path
from sltk.metrics import segmentation_metrics
from sltk.io import read_eaf

pred_dir = Path("predictions/")
ref_dir = Path("references/")

all_results = []
for pred_file in pred_dir.glob("*.eaf"):
    ref_file = ref_dir / pred_file.name

    if ref_file.exists():
        preds = read_eaf(pred_file)
        refs = read_eaf(ref_file)

        result = segmentation_metrics(preds, refs)
        result["file"] = pred_file.stem
        all_results.append(result)

# Compute averages
import numpy as np
avg_f1 = np.mean([r["boundary_f1"] for r in all_results])
print(f"Average Boundary F1: {avg_f1:.3f}")
```

---

## Metric Reference

### Translation Metrics

| Metric | Key | Range | Best | Dep | Description |
|--------|-----|-------|------|-----|-------------|
| **BLEU-1** | `bleu1` | 0-100 | Higher | `metrics` | Unigram precision with brevity penalty |
| **BLEU-2** | `bleu2` | 0-100 | Higher | `metrics` | Bigram precision with brevity penalty |
| **BLEU-3** | `bleu3` | 0-100 | Higher | `metrics` | Trigram precision with brevity penalty |
| **BLEU-4** | `bleu4` | 0-100 | Higher | `metrics` | 4-gram precision with brevity penalty (standard) |
| **ROUGE-L** | `rouge_l` | 0-1 | Higher | `metrics` | Longest common subsequence F1 |
| **chrF/chrF++** | `chrf` | 0-100 | Higher | `metrics` | Character n-gram F-score |
| **TER** | `ter` | 0-100+ | Lower | `metrics` | Translation Edit Rate |
| **METEOR** | `meteor` | 0-1 | Higher | core | Synonym-aware unigram matching (WordNet) |
| **WER** | — | 0-inf | Lower | core | Word Error Rate |
| **BLEURT** | `bleurt` | ~0-1 | Higher | `metrics-neural` | Learned BERT-based metric |
| **BERTScore** | `bertscore` | 0-1 | Higher | `metrics-neural` | Contextual embedding similarity |

!!! note "Choosing the right metric"
    - **BLEU-4**: Standard for comparing with published results
    - **chrF++**: Better for morphologically rich languages, less sensitive to tokenization
    - **TER**: Intuitive edit-based metric, complements BLEU
    - **METEOR**: Captures synonyms and paraphrases via WordNet
    - **BERTScore**: Best correlation with human judgments, but requires GPU for speed
    - **WER**: Good for gloss-level evaluation (no fluency consideration)
    - **ROUGE-L**: Good for longer texts where word order matters

### Production Metrics — Pose

| Metric | Key | Range | Best | Dep | Description |
|--------|-----|-------|------|-----|-------------|
| **MPJPE** | `mpjpe` | 0-inf | Lower | core | Mean Per Joint Position Error (L2) |
| **PA-MPJPE** | `pa_mpjpe` | 0-inf | Lower | core | Procrustes-Aligned MPJPE (rotation/scale invariant) |
| **PCK** | `pck` | 0-1 | Higher | core | Percentage of Correct Keypoints within threshold |
| **DTW-MJE** | `dtw_mje` | 0-inf | Lower | core | DTW-aligned Mean Joint Error (handles variable length) |
| **APE** | `ape_mean` | 0-inf | Lower | core | Average Position Error (per-frame mean) |
| **FGD** | — | 0-inf | Lower | core | Frechet Gesture Distance (corpus-level) |

### Production Metrics — Video

| Metric | Range | Best | Dep | Description |
|--------|-------|------|-----|-------------|
| **SSIM** | 0-1 | Higher | `metrics-video` | Structural Similarity Index |
| **PSNR** | 0-inf dB | Higher | `metrics-video` | Peak Signal-to-Noise Ratio |
| **FID** | 0-inf | Lower | `metrics-video` | Frechet Inception Distance |

### Segmentation Metrics

| Metric | Range | Best | Description |
|--------|-------|------|-------------|
| **Boundary Precision** | 0-1 | Higher | Fraction of predicted boundaries near a reference |
| **Boundary Recall** | 0-1 | Higher | Fraction of reference boundaries near a prediction |
| **Boundary F1** | 0-1 | Higher | Harmonic mean of precision and recall |
| **Mean IoU** | 0-1 | Higher | Average overlap of matched segment pairs |
| **Frame Accuracy** | 0-1 | Higher | Per-frame classification accuracy |

A boundary is considered correct (TP) if it falls within `tolerance_sec` of a reference boundary.

---

## CLI Usage

```bash
# Evaluate segmentation
sltk evaluate predictions.eaf references.eaf --task segmentation --tolerance 0.1

# Evaluate translation (default metrics: BLEU-1 through BLEU-4 + ROUGE-L)
sltk evaluate predictions.txt references.txt --task translation

# Evaluate translation with specific metrics
sltk evaluate preds.txt refs.txt --task translation -m bleu4 -m chrf -m ter -m meteor

# Evaluate pose production
sltk evaluate pred.h5 ref.h5 --task production
sltk evaluate pred.h5 ref.h5 --task production -m mpjpe -m pck --pck-threshold 0.1

# Save results to file
sltk evaluate preds.eaf refs.eaf --task segmentation -o results.json
```
