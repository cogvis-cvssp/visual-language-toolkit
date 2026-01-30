# Metrics Module

Evaluation metrics for sign language tasks.

## Overview

VLTK provides metrics for two main tasks:

| Task | Metrics | Use Case |
|------|---------|----------|
| **Segmentation** | Boundary F1, IoU | Evaluate sign boundary detection |
| **Translation** | BLEU, ROUGE, WER | Evaluate sign-to-text translation |

---

## Segmentation Metrics

### Full Evaluation

```python
from vltk.metrics import segmentation_metrics
from vltk.io import read_eaf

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
from vltk.metrics import boundary_f1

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
from vltk.metrics import segment_iou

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
from vltk.metrics.segmentation import frame_accuracy

accuracy = frame_accuracy(
    predictions,
    references,
    fps=25.0,
    total_frames=2500,
)
print(f"Frame Accuracy: {accuracy:.3f}")
```

---

## Translation Metrics

### Full Evaluation

```python
from vltk.metrics import translation_metrics

predictions = ["hello world", "how are you"]
references = ["hello there", "how are you doing"]

results = translation_metrics(
    predictions,
    references,
    metrics=["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"],
)

print(f"BLEU-1: {results['bleu1']:.1f}")
print(f"BLEU-4: {results['bleu4']:.1f}")
print(f"ROUGE-L: {results['rouge_l']:.3f}")
```

**Expected output:**
```
BLEU-1: 66.7
BLEU-4: 24.2
ROUGE-L: 0.571
```

!!! tip "Interpreting BLEU scores"
    - **BLEU-4 > 40**: Near human quality (rare for SLT)
    - **BLEU-4 20-40**: Good translation quality
    - **BLEU-4 10-20**: Understandable but imperfect
    - **BLEU-4 < 10**: Poor quality, may need improvement

### BLEU Score

```python
from vltk.metrics import bleu_score

# BLEU-4 (default)
score = bleu_score(predictions, references, n=4)
print(f"BLEU-4: {score:.1f}")

# BLEU-1 (unigrams only)
score = bleu_score(predictions, references, n=1)
print(f"BLEU-1: {score:.1f}")
```

### ROUGE Score

```python
from vltk.metrics import rouge_score

# ROUGE-L (longest common subsequence)
score = rouge_score(predictions, references, variant="rougeL")
print(f"ROUGE-L: {score:.3f}")
```

### Word Error Rate

```python
from vltk.metrics.translation import wer

error_rate = wer(predictions, references)
print(f"WER: {error_rate:.3f}")  # Lower is better
```

---

## Batch Evaluation

### Evaluate Multiple Files

```python
from pathlib import Path
from vltk.metrics import segmentation_metrics
from vltk.io import read_eaf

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

## Metric Definitions

### Segmentation Metrics

| Metric | Formula | Range | Description |
|--------|---------|-------|-------------|
| **Boundary Precision** | TP / (TP + FP) | 0-1 | Fraction of predicted boundaries near a reference |
| **Boundary Recall** | TP / (TP + FN) | 0-1 | Fraction of reference boundaries near a prediction |
| **Boundary F1** | 2PR / (P + R) | 0-1 | Harmonic mean of precision and recall |
| **Mean IoU** | intersection / union | 0-1 | Average overlap of matched segment pairs |
| **Frame Accuracy** | correct / total | 0-1 | Per-frame classification accuracy |

A boundary is considered correct (TP) if it falls within `tolerance_sec` of a reference boundary.

### Translation Metrics

| Metric | Range | Best | Description |
|--------|-------|------|-------------|
| **BLEU-1** | 0-100 | Higher | Unigram (word) precision with brevity penalty |
| **BLEU-2** | 0-100 | Higher | Bigram precision with brevity penalty |
| **BLEU-3** | 0-100 | Higher | Trigram precision with brevity penalty |
| **BLEU-4** | 0-100 | Higher | 4-gram precision with brevity penalty (standard metric) |
| **ROUGE-L** | 0-1 | Higher | Longest common subsequence F1 score |
| **WER** | 0-∞ | Lower | Word Error Rate = (S + D + I) / N substitutions, deletions, insertions |
| **chrF** | 0-100 | Higher | Character-level F-score (robust to morphology) |

!!! note "Choosing the right metric"
    - **BLEU-4**: Standard for comparing with published results
    - **WER**: Good for gloss-level evaluation (no fluency consideration)
    - **chrF**: Better for morphologically rich languages
    - **ROUGE-L**: Good for longer texts where word order matters

---

## CLI Usage

```bash
# Evaluate segmentation
vltk evaluate predictions.eaf references.eaf --task segmentation --tolerance 0.1

# Evaluate translation
vltk evaluate predictions.txt references.txt --task translation

# Save results to file
vltk evaluate preds.eaf refs.eaf --task segmentation -o results.json
```
